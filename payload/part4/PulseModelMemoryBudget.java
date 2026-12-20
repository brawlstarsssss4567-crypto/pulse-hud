package ru.pulse.hud;

/** Heap-aware model-load budget for Android devices. */
public final class PulseModelMemoryBudget {
    private static final long BYTES_PER_MIB = 1024L * 1024L;
    private static final long SAFE_HEAP_FRACTION_NUMERATOR = 3L;
    private static final long SAFE_HEAP_FRACTION_DENOMINATOR = 4L;

    private PulseModelMemoryBudget() { }

    /**
     * Allow model loading only when its estimated requirement fits within 75%
     * of the process heap class. Large-heap apps use the declared large class.
     */
    public static boolean permits(
        long requiredBytes,
        int memoryClassMb,
        int largeMemoryClassMb,
        boolean largeHeap
    ) {
        if (requiredBytes <= 0L) return false;
        int selectedClassMb = largeHeap ? largeMemoryClassMb : memoryClassMb;
        if (selectedClassMb <= 0) return false;
        long heapBytes = (long) selectedClassMb * BYTES_PER_MIB;
        long safeHeapBytes = heapBytes * SAFE_HEAP_FRACTION_NUMERATOR
            / SAFE_HEAP_FRACTION_DENOMINATOR;
        return requiredBytes <= safeHeapBytes;
    }
}
