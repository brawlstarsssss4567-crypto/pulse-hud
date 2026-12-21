package ru.pulse.hud;

/** Boundary tests for the Android process-heap safety gate. */
public final class PulseModelMemoryBudgetTest {
    private static final long MIB = 1024L * 1024L;
    private PulseModelMemoryBudgetTest() { }

    public static void main(String[] args) {
        expect(PulseModelMemoryBudget.permits(192L * MIB, 256, 512, false),
            "75% of the normal heap class should be accepted");
        expect(!PulseModelMemoryBudget.permits(192L * MIB + 1L, 256, 512, false),
            "a requirement above the safe normal-heap budget must be rejected");
        expect(PulseModelMemoryBudget.permits(300L * MIB, 256, 512, true),
            "large-heap apps should use the declared large heap class");
        expect(!PulseModelMemoryBudget.permits(0L, 256, 512, false),
            "zero-byte model estimates must be rejected");
        expect(!PulseModelMemoryBudget.permits(-1L, 256, 512, false),
            "negative model estimates must be rejected");
        expect(!PulseModelMemoryBudget.permits(1L, 0, 0, false),
            "unknown heap classes must be rejected");
        expect(!PulseModelMemoryBudget.permits(1L, 256, 0, true),
            "large-heap mode must not fall back to an unverified normal heap class");
        System.out.println("PulseModelMemoryBudgetTest: all checks passed");
    }

    private static void expect(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
