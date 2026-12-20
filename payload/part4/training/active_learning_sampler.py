"""Prioritized replay sampler for PULSE x2 training."""
from __future__ import annotations

import math
import random
import sqlite3
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Sampler


class ActiveLearningReplaySampler(Sampler[int]):
    """Visit every training tile once, then replay a small hard-example subset.

    The base permutation guarantees full epoch coverage. Extra replay draws are
    sampled with replacement from an EMA of per-tile training MSE. All state is
    CPU-resident and checkpointable; no validation/test metric enters sampling.
    """

    STATE_SCHEMA_VERSION = 1

    def __init__(
        self,
        dataset_size: int,
        *,
        replay_fraction: float = 0.10,
        warmup_epochs: int = 2,
        ema_decay: float = 0.90,
        difficulty_power: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> None:
        if isinstance(dataset_size, bool) or not isinstance(dataset_size, int) or dataset_size < 1:
            raise ValueError("dataset_size must be a positive integer.")
        if not math.isfinite(float(replay_fraction)) or not 0.0 <= replay_fraction <= 1.0:
            raise ValueError("replay_fraction must be between 0 and 1.")
        if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, int) or warmup_epochs < 0:
            raise ValueError("warmup_epochs must be a non-negative integer.")
        if not math.isfinite(float(ema_decay)) or not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1).")
        if not math.isfinite(float(difficulty_power)) or not 0.0 < difficulty_power <= 4.0:
            raise ValueError("difficulty_power must be in (0, 4].")

        self.dataset_size = dataset_size
        self.replay_fraction = float(replay_fraction)
        self.warmup_epochs = warmup_epochs
        self.ema_decay = float(ema_decay)
        self.difficulty_power = float(difficulty_power)
        self.generator = generator
        self.current_epoch = 0
        self.replay_fraction_scale = 1.0
        self.difficulty_ema = torch.zeros(dataset_size, dtype=torch.float32)
        self.observed = torch.zeros(dataset_size, dtype=torch.bool)
        self.last_epoch_stats: dict[str, int | float | bool] = {}

    @property
    def config(self) -> dict[str, int | float]:
        return {
            "replay_fraction": self.replay_fraction,
            "warmup_epochs": self.warmup_epochs,
            "ema_decay": self.ema_decay,
            "difficulty_power": self.difficulty_power,
        }

    def set_epoch(self, epoch: int, *, replay_fraction_scale: float = 1.0) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer.")
        if not math.isfinite(float(replay_fraction_scale)) or not 0.0 <= replay_fraction_scale <= 1.0:
            raise ValueError("replay_fraction_scale must be between 0 and 1.")
        self.current_epoch = epoch
        self.replay_fraction_scale = float(replay_fraction_scale)

    @property
    def replay_enabled(self) -> bool:
        return (
            self.current_epoch > self.warmup_epochs
            and self.replay_fraction * self.replay_fraction_scale > 0.0
            and bool(self.observed.any())
        )

    @property
    def replay_count(self) -> int:
        if not self.replay_enabled:
            return 0
        return max(1, int(round(self.dataset_size * self.replay_fraction * self.replay_fraction_scale)))

    def __len__(self) -> int:
        return self.dataset_size + self.replay_count

    def _sampling_probabilities(self) -> torch.Tensor:
        if bool(self.observed.any()):
            fallback = self.difficulty_ema[self.observed].mean().clamp_min(1e-12)
        else:
            fallback = torch.tensor(1.0, dtype=torch.float32)
        scores = self.difficulty_ema.clone()
        scores[~self.observed] = fallback
        scores = scores.clamp_min(float(fallback) * 0.05)
        weights = scores.pow(self.difficulty_power)
        if not torch.isfinite(weights).all() or float(weights.sum()) <= 0.0:
            return torch.full((self.dataset_size,), 1.0 / self.dataset_size, dtype=torch.float32)
        return weights / weights.sum()

    def __iter__(self) -> Iterator[int]:
        base = torch.randperm(self.dataset_size, generator=self.generator)
        replay_count = self.replay_count
        if replay_count:
            probabilities = self._sampling_probabilities()
            replay = torch.multinomial(
                probabilities,
                replay_count,
                replacement=True,
                generator=self.generator,
            )
            indices = torch.cat((base, replay))
            order = torch.randperm(indices.numel(), generator=self.generator)
            indices = indices[order]
        else:
            indices = base
        self.last_epoch_stats = {
            "epoch": self.current_epoch,
            "dataset_size": self.dataset_size,
            "draw_count": int(indices.numel()),
            "replay_draw_count": replay_count,
            "observed_samples_before_epoch": int(self.observed.sum().item()),
            "replay_enabled": bool(replay_count),
            "replay_fraction_scale": self.replay_fraction_scale,
            "effective_replay_fraction": self.replay_fraction * self.replay_fraction_scale,
        }
        return iter(indices.tolist())

    @torch.no_grad()
    def update(self, indices: torch.Tensor, per_sample_mse: torch.Tensor) -> None:
        """Update per-tile difficulty from this batch's detached per-sample MSE."""
        indices = torch.as_tensor(indices, dtype=torch.long, device="cpu").reshape(-1)
        errors = torch.as_tensor(per_sample_mse, dtype=torch.float32, device="cpu").reshape(-1)
        if indices.numel() != errors.numel():
            raise ValueError("indices and per_sample_mse must contain the same number of items.")
        if indices.numel() == 0:
            return
        if int(indices.min()) < 0 or int(indices.max()) >= self.dataset_size:
            raise ValueError("sample index is outside the training dataset.")
        if not torch.isfinite(errors).all() or bool((errors < 0).any()):
            raise ValueError("per_sample_mse values must be finite and non-negative.")

        unique, inverse = torch.unique(indices, sorted=True, return_inverse=True)
        sums = torch.zeros(unique.numel(), dtype=torch.float32)
        counts = torch.zeros(unique.numel(), dtype=torch.float32)
        sums.scatter_add_(0, inverse, errors)
        counts.scatter_add_(0, inverse, torch.ones_like(errors))
        batch_means = sums / counts.clamp_min(1.0)

        previously_observed = self.observed[unique]
        previous = self.difficulty_ema[unique]
        updated = torch.where(
            previously_observed,
            previous * self.ema_decay + batch_means * (1.0 - self.ema_decay),
            batch_means,
        )
        self.difficulty_ema[unique] = updated
        self.observed[unique] = True

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "dataset_size": self.dataset_size,
            "config": self.config,
            "current_epoch": self.current_epoch,
            "replay_fraction_scale": self.replay_fraction_scale,
            "difficulty_ema": self.difficulty_ema.clone(),
            "observed": self.observed.clone(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported active-learning sampler checkpoint schema.")
        if state.get("dataset_size") != self.dataset_size:
            raise ValueError("Active-learning sampler checkpoint dataset size does not match.")
        if state.get("config") != self.config:
            raise ValueError("Active-learning sampler checkpoint configuration does not match.")
        scores = torch.as_tensor(state.get("difficulty_ema"), dtype=torch.float32, device="cpu")
        observed = torch.as_tensor(state.get("observed"), dtype=torch.bool, device="cpu")
        if scores.shape != (self.dataset_size,) or observed.shape != (self.dataset_size,):
            raise ValueError("Active-learning sampler checkpoint tensors have invalid shapes.")
        if not torch.isfinite(scores).all() or bool((scores < 0).any()):
            raise ValueError("Active-learning sampler checkpoint contains invalid scores.")
        epoch = state.get("current_epoch", 0)
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Active-learning sampler checkpoint epoch is invalid.")
        replay_scale = float(state.get("replay_fraction_scale", 1.0))
        if not math.isfinite(replay_scale) or not 0.0 <= replay_scale <= 1.0:
            raise ValueError("Active-learning sampler checkpoint replay scale is invalid.")
        self.difficulty_ema.copy_(scores)
        self.observed.copy_(observed)
        self.current_epoch = epoch
        self.replay_fraction_scale = replay_scale



class BoundedShuffleSampler(Sampler[int]):
    """O(buffer_size)-memory epoch permutation for very large training corpora."""

    STATE_SCHEMA_VERSION = 1

    def __init__(self, dataset_size: int, *, buffer_size: int = 8192, seed: int = 20261219) -> None:
        if isinstance(dataset_size, bool) or not isinstance(dataset_size, int) or dataset_size < 1:
            raise ValueError("dataset_size must be a positive integer.")
        if isinstance(buffer_size, bool) or not isinstance(buffer_size, int) or buffer_size < 2:
            raise ValueError("buffer_size must be an integer >= 2.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.dataset_size = dataset_size
        self.buffer_size = min(buffer_size, dataset_size)
        self.seed = seed
        self.current_epoch = 0
        self.generator = torch.Generator(device="cpu")
        self.last_epoch_stats: dict[str, int | float | bool] = {}

    @property
    def config(self) -> dict[str, int]:
        return {"buffer_size": self.buffer_size, "seed": self.seed}

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer.")
        self.current_epoch = epoch
        self.generator.manual_seed(self.seed + epoch)

    def __len__(self) -> int:
        return self.dataset_size

    def __iter__(self) -> Iterator[int]:
        iterator = iter(range(self.dataset_size))
        buffer = [next(iterator) for _ in range(self.buffer_size)]
        yielded = 0
        for incoming in iterator:
            slot = int(torch.randint(len(buffer), (1,), generator=self.generator).item())
            outgoing = buffer[slot]
            buffer[slot] = incoming
            yielded += 1
            yield outgoing
        while buffer:
            slot = int(torch.randint(len(buffer), (1,), generator=self.generator).item())
            yielded += 1
            yield buffer.pop(slot)
        self.last_epoch_stats = {
            "epoch": self.current_epoch,
            "dataset_size": self.dataset_size,
            "draw_count": yielded,
            "replay_draw_count": 0,
            "shuffle_buffer_size": self.buffer_size,
            "replay_enabled": False,
            "sampler": "bounded_shuffle_v1",
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "sampler": "bounded_shuffle_v1",
            "dataset_size": self.dataset_size,
            "config": self.config,
            "current_epoch": self.current_epoch,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("schema_version") != self.STATE_SCHEMA_VERSION
            or state.get("sampler") != "bounded_shuffle_v1"
        ):
            raise ValueError("Unsupported bounded-shuffle sampler checkpoint schema.")
        if state.get("dataset_size") != self.dataset_size:
            raise ValueError("Bounded-shuffle sampler dataset size does not match.")
        if state.get("config") != self.config:
            raise ValueError("Bounded-shuffle sampler configuration does not match.")
        epoch = state.get("current_epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Bounded-shuffle sampler checkpoint epoch is invalid.")
        generator_state = state.get("generator_state")
        if not isinstance(generator_state, torch.Tensor):
            raise ValueError("Bounded-shuffle sampler generator state is missing.")
        self.generator.set_state(generator_state)
        self.current_epoch = epoch



class SQLiteAdaptiveReplaySampler(Sampler[int]):
    """Disk-backed hard-example replay for indexed corpora.

    The base stream still visits every dataset index exactly once. Additional
    replay draws come from a bounded pool of the hardest observed source images.
    Difficulty scores live in a separate SQLite database, never in the audited
    corpus index and never as an O(dataset_size) RAM tensor.
    """

    STORE_SCHEMA_VERSION = 1

    def __init__(
        self,
        dataset_size: int,
        *,
        database_path: str | Path,
        dataset_fingerprint: str,
        patches_per_image: int = 1,
        replay_fraction: float = 0.05,
        warmup_epochs: int = 2,
        ema_decay: float = 0.90,
        shuffle_buffer_size: int = 65536,
        seed: int = 20261220,
        max_tracked_samples: int = 500000,
        max_replay_candidates: int = 8192,
        flush_threshold: int = 4096,
    ) -> None:
        if isinstance(dataset_size, bool) or not isinstance(dataset_size, int) or dataset_size < 1:
            raise ValueError("dataset_size must be a positive integer.")
        if isinstance(patches_per_image, bool) or not isinstance(patches_per_image, int) or patches_per_image < 1:
            raise ValueError("patches_per_image must be a positive integer.")
        if dataset_size % patches_per_image:
            raise ValueError("dataset_size must be divisible by patches_per_image.")
        if not math.isfinite(float(replay_fraction)) or not 0.0 <= replay_fraction <= 1.0:
            raise ValueError("replay_fraction must be between 0 and 1.")
        if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, int) or warmup_epochs < 0:
            raise ValueError("warmup_epochs must be a non-negative integer.")
        if not math.isfinite(float(ema_decay)) or not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1).")
        if min(shuffle_buffer_size, max_tracked_samples, max_replay_candidates, flush_threshold) < 1:
            raise ValueError("shuffle and bounded-store capacities must be positive.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer.")
        fingerprint = str(dataset_fingerprint).lower()
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("dataset_fingerprint must be a SHA-256 hex digest.")

        self.dataset_size = dataset_size
        self.patches_per_image = patches_per_image
        self.image_count = dataset_size // patches_per_image
        self.database_path = Path(database_path).resolve()
        self.dataset_fingerprint = fingerprint
        self.replay_fraction = float(replay_fraction)
        self.warmup_epochs = warmup_epochs
        self.ema_decay = float(ema_decay)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.seed = int(seed)
        self.max_tracked_samples = int(max_tracked_samples)
        self.max_replay_candidates = int(max_replay_candidates)
        self.flush_threshold = int(flush_threshold)
        self.track_stride = max(1, math.ceil(self.image_count / self.max_tracked_samples))
        self.current_epoch = 0
        self.replay_fraction_scale = 1.0
        self._pending: dict[int, tuple[float, int]] = {}
        self._connection: sqlite3.Connection | None = None

        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database_path, timeout=60.0)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.execute("PRAGMA temp_store=MEMORY")
        self._connection.execute("PRAGMA busy_timeout=60000")
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS astra_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS sample_difficulty (
                sample_index INTEGER PRIMARY KEY,
                score REAL NOT NULL,
                observations INTEGER NOT NULL,
                updated_epoch INTEGER NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS astra_difficulty_rank_idx "
            "ON sample_difficulty(score DESC, sample_index ASC)"
        )
        expected_meta = {
            "schema_version": str(self.STORE_SCHEMA_VERSION),
            "dataset_size": str(self.dataset_size),
            "patches_per_image": str(self.patches_per_image),
            "dataset_fingerprint": self.dataset_fingerprint,
            "track_stride": str(self.track_stride),
        }
        existing_meta = dict(self._connection.execute("SELECT key, value FROM astra_meta"))
        if existing_meta and any(existing_meta.get(key) != value for key, value in expected_meta.items()):
            self._connection.close()
            self._connection = None
            raise ValueError("Astra difficulty store belongs to a different dataset or configuration.")
        self._connection.executemany(
            "INSERT OR IGNORE INTO astra_meta(key, value) VALUES(?, ?)",
            list(expected_meta.items()),
        )
        self._connection.commit()

    @property
    def config(self) -> dict[str, int | float | str]:
        return {
            "strategy": "astra_sqlite_hard_replay_v1",
            "dataset_size": self.dataset_size,
            "patches_per_image": self.patches_per_image,
            "dataset_fingerprint": self.dataset_fingerprint,
            "replay_fraction": self.replay_fraction,
            "warmup_epochs": self.warmup_epochs,
            "ema_decay": self.ema_decay,
            "shuffle_buffer_size": self.shuffle_buffer_size,
            "seed": self.seed,
            "max_tracked_samples": self.max_tracked_samples,
            "max_replay_candidates": self.max_replay_candidates,
            "flush_threshold": self.flush_threshold,
        }

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("Astra difficulty store is closed.")
        return self._connection

    @property
    def observed_sample_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM sample_difficulty").fetchone()[0])

    def set_epoch(self, epoch: int, *, replay_fraction_scale: float = 1.0) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("epoch must be a positive integer.")
        if not math.isfinite(float(replay_fraction_scale)) or not 0.0 <= replay_fraction_scale <= 1.0:
            raise ValueError("replay_fraction_scale must be between 0 and 1.")
        self.current_epoch = epoch
        self.replay_fraction_scale = float(replay_fraction_scale)

    @property
    def replay_count(self) -> int:
        if (
            self.current_epoch <= self.warmup_epochs
            or self.replay_fraction <= 0.0
            or self.replay_fraction_scale <= 0.0
            or self.observed_sample_count < 1
        ):
            return 0
        return max(1, int(round(self.dataset_size * self.replay_fraction * self.replay_fraction_scale)))

    def __len__(self) -> int:
        return self.dataset_size + self.replay_count

    def _flush(self) -> None:
        if not self._pending:
            return
        rows = [
            (index, total / count, count, self.current_epoch)
            for index, (total, count) in self._pending.items()
        ]
        self.connection.executemany(
            """
            INSERT INTO sample_difficulty(sample_index, score, observations, updated_epoch)
            VALUES(?, ?, ?, ?)
            ON CONFLICT(sample_index) DO UPDATE SET
                score = sample_difficulty.score * ?
                    + excluded.score * (1.0 - ?),
                observations = sample_difficulty.observations + excluded.observations,
                updated_epoch = excluded.updated_epoch
            """,
            [(*row, self.ema_decay, self.ema_decay) for row in rows],
        )
        self.connection.commit()
        self._pending.clear()

    def flush(self) -> None:
        """Persist buffered scores before checkpointing or selecting replay candidates."""
        self._flush()

    def update(self, indices: torch.Tensor, per_sample_mse: torch.Tensor) -> None:
        """Accumulate per-sample errors using bounded RAM and image-level keys."""
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device="cpu").reshape(-1)
        error_tensor = torch.as_tensor(per_sample_mse, dtype=torch.float32, device="cpu").reshape(-1)
        if index_tensor.numel() != error_tensor.numel():
            raise ValueError("indices and per_sample_mse must contain the same number of items.")
        if index_tensor.numel() == 0:
            return
        if int(index_tensor.min()) < 0 or int(index_tensor.max()) >= self.dataset_size:
            raise ValueError("sample index is outside the training dataset.")
        if not torch.isfinite(error_tensor).all() or bool((error_tensor < 0).any()):
            raise ValueError("per_sample_mse values must be finite and non-negative.")

        for sample_index, error in zip(index_tensor.tolist(), error_tensor.tolist()):
            image_index = int(sample_index) // self.patches_per_image
            # A deterministic, evenly spaced subset bounds the disk index size.
            if (image_index + self.seed) % self.track_stride:
                continue
            total, count = self._pending.get(image_index, (0.0, 0))
            self._pending[image_index] = (total + float(error), count + 1)
        if len(self._pending) >= self.flush_threshold:
            self._flush()

    def _hard_candidates(self) -> list[int]:
        observed = self.observed_sample_count
        if observed < 1:
            return []
        # Restrict replay to the hardest 10% of observed examples, with a
        # hard upper bound so selection stays efficient on very large corpora.
        hard_pool = max(1, math.ceil(observed * 0.10))
        limit = min(observed, self.max_replay_candidates, hard_pool)
        rows = self.connection.execute(
            "SELECT sample_index FROM sample_difficulty "
            "ORDER BY score DESC, sample_index ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [int(row[0]) for row in rows]

    def __iter__(self) -> Iterator[int]:
        self._flush()
        replay_count = self.replay_count
        candidates = self._hard_candidates() if replay_count else []
        if not candidates:
            replay_count = 0

        base_sampler = BoundedShuffleSampler(
            self.dataset_size,
            buffer_size=self.shuffle_buffer_size,
            seed=self.seed,
        )
        base_sampler.set_epoch(self.current_epoch)
        base_iterator = iter(base_sampler)
        base_remaining = self.dataset_size
        replay_remaining = replay_count
        rng = random.Random(self.seed + self.current_epoch * 1000003)
        self.last_epoch_stats = {
            "epoch": self.current_epoch,
            "dataset_size": self.dataset_size,
            "draw_count": self.dataset_size + replay_count,
            "replay_draw_count": replay_count,
            "observed_samples_before_epoch": self.observed_sample_count,
            "replay_enabled": bool(replay_count),
            "replay_fraction_scale": self.replay_fraction_scale,
            "effective_replay_fraction": self.replay_fraction * self.replay_fraction_scale,
            "tracked_sample_cap": self.max_tracked_samples,
            "tracked_sample_stride": self.track_stride,
        }

        # Randomly interleave replay events with the O(buffer)-memory base stream.
        while base_remaining or replay_remaining:
            take_replay = replay_remaining > 0 and (
                base_remaining == 0
                or rng.random() < replay_remaining / (base_remaining + replay_remaining)
            )
            if take_replay:
                image_index = rng.choice(candidates)
                patch_offset = rng.randrange(self.patches_per_image)
                yield image_index * self.patches_per_image + patch_offset
                replay_remaining -= 1
            else:
                yield next(base_iterator)
                base_remaining -= 1

    def state_dict(self) -> dict[str, object]:
        self._flush()
        return {
            "schema_version": self.STORE_SCHEMA_VERSION,
            "sampler": "astra_sqlite_hard_replay_v1",
            "dataset_size": self.dataset_size,
            "config": self.config,
            "dataset_fingerprint": self.dataset_fingerprint,
            "current_epoch": self.current_epoch,
            "replay_fraction_scale": self.replay_fraction_scale,
            "observed_samples": self.observed_sample_count,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("schema_version") != self.STORE_SCHEMA_VERSION
            or state.get("sampler") != "astra_sqlite_hard_replay_v1"
        ):
            raise ValueError("Unsupported Astra SQLite sampler checkpoint schema.")
        if state.get("dataset_size") != self.dataset_size:
            raise ValueError("Astra sampler checkpoint dataset size does not match.")
        if state.get("dataset_fingerprint") != self.dataset_fingerprint or state.get("config") != self.config:
            raise ValueError("Astra sampler checkpoint dataset or configuration does not match.")
        epoch = state.get("current_epoch", 0)
        scale = float(state.get("replay_fraction_scale", 1.0))
        expected_observed = state.get("observed_samples", 0)
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Astra sampler checkpoint epoch is invalid.")
        if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
            raise ValueError("Astra sampler checkpoint replay scale is invalid.")
        if isinstance(expected_observed, bool) or not isinstance(expected_observed, int) or expected_observed < 0:
            raise ValueError("Astra sampler checkpoint observed sample count is invalid.")
        if self.observed_sample_count < expected_observed:
            raise ValueError("Astra difficulty database is older than its checkpoint; restore the matching SQLite artifact.")
        self.current_epoch = epoch
        self.replay_fraction_scale = scale

    def close(self) -> None:
        if self._connection is not None:
            self._flush()
            self._connection.close()
            self._connection = None
