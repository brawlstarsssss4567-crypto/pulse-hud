# Pulse 3.6 · Hephaestus

**Обзор → Лаунчер**. Касание значка запускает приложение по профилю. Удержание открывает режимы и избранное. Для Live разрешите показ поверх окон и подтвердите именно это приложение в выборе Android. После согласия Pulse отправляет команду запуска выбранного приложения. Если выбрать другое окно в Android, кадры могут не совпасть с открытым приложением. Для смены источника завершите Live и повторите выбор.

| Профиль | Что происходит |
| --- | --- |
| Быстрый SR | Нейросетевое увеличение до 1920×1080, без фиксированной паузы между запросами в обычном тепловом режиме |
| Чёткость 2К | До 2560×1440, с ограничением частоты обработки |
| Плавность | Оценка движения по соседним кадрам на уменьшенной копии |
| Без Live | Обычный запуск без захвата, в том числе до Android 14 |

Путь SR получает последний доступный буфер ImageReader на потоке OpenGL и загружает его в текстуру без отдельного копирования всего кадра в Kotlin. Захват, загрузка в GPU и композитинг всё ещё занимают время. Нулевую задержку и ускорение игр это не гарантирует.

### Свет и V6

В Студии для фонового затенения теперь используются 6 лучей вместо 3 и заново обученный фильтр с 24 скрытыми элементами вместо 12. На 10 контрольных кадрах ошибка видимости RMSE относительно 128 лучей снизилась с 0,013595 до 0,012887. Это тест сцен Pulse, а не измерение FPS сторонних игр.

[Пилот V6 Hephaestus](research/hephaestus.py) · [Результаты и веса](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/51383977287). Две ветви V6 для контуров и гладких областей дают 332 928 параметров против 166 464. После 128 шагов на синтетических данных PSNR составил 25,407 против 25,370 дБ, медиана CPU 35,88 против 16,81 мс. Это отдельный эксперимент PyTorch. В APK работают компактные шейдерные модели.

## Предыдущая публичная версия · Orbit 3.5

[**Скачать Pulse 3.5 для Android · тестовый APK**](https://github.com/brawlstarsssss4567-crypto/pulse-hud/releases/download/v3.5.0-orbit.1/Pulse-Orbit-3.5-debug.apk) · [ZIP, скриншоты и описание релиза](https://github.com/brawlstarsssss4567-crypto/pulse-hud/releases/tag/v3.5.0-orbit.1)

Android 8+ · Live для Android 14+ · Тестовая сборка устанавливается рядом с 3.4.

**Как выглядит затмение на твоём телефоне?** Запусти «Сцену с лучами», выбери любимый момент и поделись кадром. Для первого опыта хватит встроенной сцены. Аккаунт и доступ к экрану не нужны.

![Затмение · сцена Pulse](kotlin/app/src/main/res/drawable-nodpi/eclipse.jpg)

**Попробуй за минуту** · [Сборки Android](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/workflows/native.yml?query=branch%3Apulse-eclipse-android17) · [Сообщить об ошибке](https://github.com/brawlstarsssss4567-crypto/pulse-hud/issues)

### Челлендж «Моё затмение»

Открой **Сцена с лучами → Пауза → Кадр**. Выбери, кому отправить PNG. По желанию добавь модель телефона, версию Android и тег **#PulseOrbit**. Не включай личные данные. Если сравниваешь скорость, укажи разрешение и режим. FPS Студии относится только к её сцене.

### Первый запуск

- Пройди три коротких шага или нажми «Пропустить». Повторить можно через «Обзор → Обучение».
- Удерживай значок Pulse для быстрого доступа к сцене и 2К на совместимых лаунчерах.
- **Сделать движение плавнее** включает отдельный режим интерполяции. **Улучшить до 2К** выбирает нейросетевое увеличение.

### Как работает Pulse Live

1. **Обзор → Улучшить до 2К** открывает системный выбор окна. При первом запуске разрешите показ поверх окон и вернитесь в Pulse. Выберите одно приложение. При выборе всего экрана в обработку попадут и другие окна. Защищённое содержимое может оказаться чёрным.
2. В тестовой версии 3.5 Live запускается на весь экран. Полупрозрачный слой пропускает касания, если это разрешено Android и выбранным приложением. Перетащите панель за заголовок. Нажмите «Окно» для компактного режима или «Экран» для возврата. Нажмите × для завершения. Системное разрешение требуется для каждого сеанса.
3. **Пример 2К** запускает тот же GPU-фильтр на встроенном изображении без захвата экрана. **Все → Все приложения** открывает поиск по названию и пакету среди доступных приложений с иконкой запуска.
4. **Все → Качество изображения** переключает режим следующего сеанса. Чёткость запускает пространственный фильтр Mobile SR ×2 на GPU без истории. Размер входа вписывается в 1280×720 с учётом ориентации, выходной буфер до 2560×1440. Окно масштабируется под экран. Фильтр обучался на сценах Студии, качество в других приложениях может отличаться. В энергосбережении и при умеренном нагреве разрешение снижается. При сильном нагреве сеанс завершается.
5. Плавность использует меньшую копию до 480 пикселей по длинной стороне. FG строит промежуточный кадр при уверенном совпадении блоков. Результат отмечается «+ кадр». Режимы чёткости и плавности работают по отдельности. Если обработка на GPU недоступна, Live может перейти к облегчённому режиму.
6. **Обзор → Сцена с лучами** запускает собственную сцену с тенями и отражениями. В 3.5 она открывается горизонтально. Нажатие по сцене скрывает или возвращает панель. Для ручной настройки до 1440p откройте Студию. HUD запрашивает восстановление после выгрузки процесса системой. Ручная остановка завершает сеанс.

Поток Live обрабатывается локально без записи и звука. Возможны задержка и нагрев.

Эффект виден только в плавающем окне. FPS и освещение самой игры не меняются. Запуск приложения через Pulse не открывает его буферы глубины и движения. NVIDIA DLSS и RTX здесь не подключены.

## Студия Eclipse

**Сколько стоит красивый кадр на твоём телефоне?** Передвинь разделитель по затмению, сравни линейное увеличение и Mobile SR ×2, затем замерь время кадра в двух режимах. Или выбери собственный скриншот и обучи фильтр прямо на телефоне.



[Нативное приложение](kotlin/) · [Сборки Android 17](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/workflows/native.yml?query=branch%3Apulse-eclipse-android17) · [Модель затенения](kotlin/lab/fit.py)

## Попробовать за минуту

1. **Обзор → Запустить сцену.** Слева исходный кадр с линейным увеличением. Справа результат обработки. Разделитель доступен в режиме Mobile SR без интерполяции. «Поделиться кадром» открывает системное меню с PNG.
2. **Студия → Начать серию.** Pulse четырежды проиграет одинаковое движение. Порядок A B B A помогает увидеть влияние порядка запусков. В журнале сохраняются интервалы кадров, настройки и p95.
3. **Обзор → Свой кадр ×2.** Попробуй на встроенном изображении или открой свой снимок. Фильтр обучается локально. При слабом результате Pulse сохраняет линейное увеличение. Нажми «Сохранить PNG», чтобы выбрать новый файл.
4. **Все → Строка игры → Выбрать профиль HUD.** Привяжи профиль HUD к игре и запускай её вручную. Автоматическое переключение требует отдельного доступа к статистике Android.

## Где работает графика

Приложение написано на Kotlin. Рендерер выполняет шейдеры GLSL ES 3.0. В APK нет WebView и нет разрешения на интернет. Сцены Pulse используют собственные модели, программные пересечения лучей с геометрией и историю кадров. NVIDIA DLSS, аппаратный Vulkan RT, внешние веса ONNX и вмешательство в рендер сторонних игр в эту сборку не входят.

Это экспериментальная ветка для проверки. Установка отдельна от Hephaestus. Профили и разрешения Hephaestus остаются в старом приложении. Подпись CI отладочная. Для обычного выпуска нужны стабильный ключ и проверка на реальных телефонах.

<details>
<summary>Архив проекта Black Hole, Capacitor и V6</summary>

# Pulse: Black Hole

Pulse: Black Hole is being developed as a full Android platform for device intelligence, game performance, the native HUD, graphics research, AI, automation, analytics and a safe extension ecosystem.

## Five-part coordinated update — internal integration, not a public release

All five parts are being integrated and validated as one coordinated update. The work remains on `pulse-black-hole-foundation`; it will not be merged into `main`, tagged, announced or distributed until all five parts and their physical-device release gates are complete. CI APK builds are for internal verification only and are not published as interim downloads.

1. **Core, telemetry and Device Profile** — implemented and verified by a successful internal Android build.
2. **Device Bridge and Black Hole Overlay** — internal CI passed: all tests, Android debug compilation and packaged native/API verification are green. Physical-device validation remains.
3. **Gaming Engine** — implemented and internally CI-verified: consent-aware game recognition, persistent foreground/game-session state, six user modes and a thermal guard for PULSE HUD scheduling. Physical-device validation remains.
4. **PULSE Graphics Lab** — versioned renderer contract, Android graphics capability bridge, spatial/temporal reconstruction and frame-interpolation shader prototypes, depth-aware denoising, screen-space AO/reflections, and Unity/Unreal integration boundaries. PULSE x2 has completed only a 128-tile/1-epoch CPU pilot: +0.01585 dB PSNR and +0.000839 SSIM on the deployed Android 64×64 tile path. The strict production quality gate is not met; full GPU training, owner-key signing and physical-device validation remain pending.
5. **PULSE What's New + AI Lab** — first-run animated update tour, replay/skip support and a dedicated AI Lab tab with live Android/ONNX/model diagnostics and safe model load/unload controls. The training action remains disabled until a real on-device training backend, dataset pipeline, checkpointing and quality gate are implemented; no fake epochs or progress are shown.

## Source and migration architecture

The audited starting point is Astra 3.2 (Capacitor 6 + Java Android bridge). This is a migration shell, not the target architecture. The platform target remains Kotlin + Jetpack Compose, with C++/Vulkan for compatible native graphics modules.

The native source of truth is in `native/android/`. The web UI and bridge live under `www/`; automated regression tests are in `tests/`. GitHub Actions reconstructs the audited baseline, applies the versioned Core and update patches, runs the test suite, builds a debug APK and verifies its native bridge classes and app assets. No workflow artifact is published or uploaded during internal verification.

## Part 1 — Core, telemetry and Device Profile

- Existing Astra consent and permission center preserved.
- Shared capability registry and telemetry provenance contract.
- Availability labels REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE.
- Privacy-safe Device Profile using public Android APIs; no IMEI, serial numbers or unique hardware identifiers.
- Unsupported GPU load and external-game FPS remain unavailable.

## Part 2 — Device Bridge and Black Hole Overlay

- `DeviceBridge` exposes only the allow-listed operations `overlay.start`, `overlay.stop`, `overlay.options` and `profile.set`. There is no arbitrary method dispatch, shell execution or implicit Root access.
- `getDeviceBridgeState` and `getOverlayState` expose separate in-app consent, Android permission, service and real window-attachment state.
- Overlay start requires overlay consent, `SYSTEM_ALERT_WINDOW`, notification consent and Android notification readiness.
- A start is only reported as RUNNING after the foreground service and the attached `WindowManager` view are confirmed.
- Duplicate start requests are prevented while a service is starting; a new start is rejected while a previous stop is pending.
- On permission revocation, the service stops and the UI reports a blocked state rather than a healthy HUD.
- The foreground notification includes a direct Stop action. Drag position, size and opacity remain user-controlled and persist locally.

## Part 3 — PULSE Gaming Engine <implemented; internal CI passed; physical-device validation pending>

- Added `PulseGamingEngine` with six allow-listed modes: BLACK HOLE MAX, COMPETITIVE, BALANCED, BATTERY SAVER, THERMAL SHIELD and AI ADAPTIVE.
- Added `PulseUsageEventState` to reduce Android UsageEvents lifecycle signals. The profile engine bootstraps recent history, then polls incrementally with overlap and a bounded cache so a long-running foreground app is not lost merely because its resume event is older than one minute.
- Game recognition requires the existing Usage Access consent, Android Usage Access permission and enabled automation. The detector fails closed when any requirement is missing.
- Game-session timing is separate from generic foreground-app state and starts only when a game is identified by Android's application category or an explicit/supported package rule.
- Thermal Guard uses public Android thermal status/headroom, battery temperature when available and Power Save state. It reduces PULSE HUD sampling/update work under thermal or battery pressure.
- Mode changes are validated against a native allow-list and persisted through `setGamingMode`. The UI explains that modes affect PULSE profiles/HUD cadence; they do not overclock or control another game's threads.
- External-game FPS and GPU load remain unavailable unless a real renderer/device integration provides them.

Internal verification:
- `npm test`: **57 passed, 0 failed**.
- Java policy and UsageEvents state reducer tests passed.
- `node --check` passed for all JavaScript files.
- GitHub Actions run `50369840854` passed: source restoration, Parts 1–3 application, Java tests, 57 regression tests, JavaScript syntax, Gradle Android debug build and packaged native/asset verification.
- The APK was built only in the CI runner for verification; it was not uploaded or released.
- Physical-device lifecycle, game recognition, thermal behavior and Samsung One UI validation remain pending.
## Part 4 — PULSE Graphics Lab (internal CI passed; PULSE x2 production gate pending)

- Added a versioned PULSE Graphics SDK v1 frame contract with bounded dimensions, explicit formats, frame IDs/timestamps and validation of optional depth/motion planes.
- Added Android capability reporting for GLES version, Vulkan feature declarations, API level and supported ABIs. Runtime Vulkan extensions, ray-query support, renderer attachment and GPU memory are not inferred from package declarations.
- Added native graphics modes and persisted user feature preferences through the existing native bridge. Preferences do not activate rendering without an integrated renderer.
- Added spatial Catmull-Rom reconstruction, temporal reprojection/depth rejection, depth-aware denoising, bidirectional motion-vector interpolation, screen-space AO and approximate screen-space reflection shader prototypes.
- Added Unity and Unreal integration boundary examples. The renderer remains responsible for render-graph resources, barriers, descriptors, synchronization and presentation.
- Added Java, C++ and JavaScript contract tests plus GLSL compilation to internal CI. Internal Android verification run `50482890685` passed, including APK/DEX verification.
- Added a reproducible CC0 LUCID data pipeline, deterministic mobile 128×128 training crops, resumable CUDA training, independent tiled benchmark matching the Android 64×64 input/128×128 output ABI, ONNX CPU parity, unique-sample audit gates and owner-pinned P-256 signing.
- Latest CPU pilot (128 unique tiles, 1 epoch, 136 held-out scenes): +0.01585 dB global PSNR and +0.000839 mean SSIM versus bicubic; ONNX parity max error ~2.38×10⁻⁷. The gate correctly reports `INSUFFICIENT_TRAINING_SCALE`; no signed production model is bundled.
- Full training requires a real NVIDIA GPU runner plus repository-owned signing secret and public-key fingerprint. See [PULSE x2 GPU runner setup](docs/PULSE-X2-GPU-RUNNER-SETUP.md).
- Complete hardware ray tracing, renderer integration and physical-device performance measurements remain future engineering gates.

## Local checks

Node.js 18+:

```bash
npm install
npm test
npm run serve
```

Android debug verification additionally requires JDK 17, Android SDK Platform 34 and Build Tools 34.0.0:

```bash
npm run android:debug
```

The internal build version is `3.3.0-dev.2`. The release version is intentionally reserved until the five-part update passes physical-device, model-quality and renderer-integration gates. The internal workflow now applies Parts 1–5 in one reconstructed Android build and verifies the AI Lab assets. The internal debug APK is retained as a seven-day GitHub Actions artifact for device validation; no public release is created. Physical-device validation for Parts 2–4 on Samsung One UI and other supported Android versions is still required.

## Platform and graphics constraints

Device metrics are marked real, estimated, experimental or unavailable. No fake external-game FPS, GPU temperature or overclock controls are exposed. Android and OEM firmware retain control of CPU/GPU clocks and thermal limits. PULSE DLSS/RTX research will use an owned test renderer and supported Unity/Unreal integrations; it cannot be injected universally into unrelated third-party games without renderer integration and the required frame/depth/motion data.

</details>
