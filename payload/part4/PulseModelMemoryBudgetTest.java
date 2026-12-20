package ru.pulse.hud;

public final class PulseModelMemoryBudgetTest {
    private static final long MIB = 1024L * 1024L;

    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    public static void main(String[] args) {
        check(PulseModelMemoryBudget.permits(180L * MIB, 256, 512, false),
            "allow below 75 percent of normal application heap");
        check(!PulseModelMemoryBudget.permits(193L * MIB, 256, 512, false),
            "reject above normal application heap safety fraction");
        check(PulseModelMemoryBudget.permits(360L * MIB, 256, 512, true),
            "use large heap class only when largeHeap is declared");
        check(!PulseModelMemoryBudget.permits(385L * MIB, 256, 512, true),
            "reject above large application heap safety fraction");
        check(!PulseModelMemoryBudget.permits(1L, 0, 0, false),
            "reject unavailable heap class");
        check(!PulseModelMemoryBudget.permits(0L, 256, 512, false),
            "reject non-positive model budget");
        check(!PulseModelMemoryBudget.permits(-1L, 256, 512, false),
            "reject negative model budget");
        System.out.println("PulseModelMemoryBudgetTest: PASS");
    }
}
