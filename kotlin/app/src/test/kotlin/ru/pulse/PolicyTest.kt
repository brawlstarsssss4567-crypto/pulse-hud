package ru.pulse
import org.junit.Test
import org.junit.Assert.*
class PolicyTest {
    @Test fun presets(){
        assertEquals(6,Mode.entries.size)
        assertEquals("320×180 → 640×360",Mode.FAST.config.size)
        assertEquals(6000L,Mode.FAST.interval(Profile.GAME))
        assertEquals(18000L,Mode.FAST.interval(Profile.ECO))
    }
    @Test fun downshift(){
        var c=Mode.ADAPT.config
        val a=Adaptive()
        for(fps in listOf(43.0,59.0,41.0)) assertEquals(c,a.sample(c,fps))
        c=a.sample(c,41.0)
        assertEquals(540,c.h)
        repeat(4){ c=a.sample(c,30.0) }
        assertEquals(360,c.h)
        assertFalse(c.rays)
    }
    @Test fun metrics(){
        val s=measure(List(19){10.0}+110.0,4)
        assertEquals(10.0,s.p95,0.01)
        assertEquals(66.67,s.fps,0.01)
    }
}
