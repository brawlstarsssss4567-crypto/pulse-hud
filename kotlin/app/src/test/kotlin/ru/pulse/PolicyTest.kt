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

class EclipseTest {
    @Test fun matchingWorkloads(){
        for(scene in listOf(true,false)){
            val plan=pairedRuns(scene)
            assertEquals(plan[0],plan[3])
            assertEquals(plan[1],plan[2])
            assertEquals(plan[0].copy(scale=Scale.SR,history=true),plan[1])
            assertTrue(plan.all{it.eclipse==scene && it.lighting && !it.interpolate})
        }
        assertEquals(1f,trajectory(60),0f)
    }
    @Test fun dependents(){
        assertFalse(Config(540,Scale.LINEAR,midpoint=true).interpolate)
        assertFalse(Config(540,Scale.SR,rays=false,ao=true).lighting)
        assertTrue(Config(540,Scale.SR,midpoint=true).interpolate)
    }
    @Test fun excludeHome(){
        for(pkg in listOf("self","home","","com.android.settings","com.android.systemui"))
            assertFalse(externalApp(pkg,"self","home"))
        assertTrue(externalApp("example.game","self","home"))
    }
}

class SessionTest {
    @Test fun delayedPauseAndReturn(){
        val session=AppSession()
        session.resume("game","menu",true)
        session.resume("game","level",true)
        session.pause("game","menu")
        assertEquals("game",session.current)
        session.resume("launcher","home",false)
        assertEquals("",session.current)
        assertEquals("game",session.recent)
        session.resume("self","MainActivity",false)
        assertEquals("game",session.recent)
        session.reset()
        assertEquals("",session.recent)
    }
    @Test fun snapshot(){
        val times=MutableList(60){14.0}
        val s=measure(times,55)
        times.clear()
        assertEquals(60,s.times.size)
    }
}

class LocalSRTest {
    @Test fun flatImage(){
        val color=0xff4c88aa.toInt()
        val model=LocalSR(IntArray(65*49){color},65,49)
        val fit=model.fit()
        assertFalse(fit.useModel)
        val row=IntArray(4*65)
        for(y in listOf(0,24,48)){
            model.renderRow(y,fit,row)
            assertTrue(row.all{it==color})
        }
    }
    @Test fun edges(){
        val model=LocalSR(IntArray(192*96){if(it%20<10)-1 else 0xff000000.toInt()},192,96)
        val fit=model.fit()
        assertTrue(fit.learned.isFinite())
        assertTrue(fit.useModel)
        val row=IntArray(4*192)
        model.renderRow(47,fit,row)
        assertTrue(row.all{it ushr 24==255})
    }
}

class MotionTest {
    @Test fun launcherSpeed(){
        assertEquals(960 to 540,liveInput(1920,1080,false,true))
        assertEquals(360 to 640,liveInput(1080,1920,true,true))
    }
    @Test fun liveRatio(){
        assertEquals(1280 to 720,liveInput(1920,1080,false))
        assertEquals(720 to 1280,liveInput(1080,1920,false))
        assertEquals(640 to 360,liveInput(1920,1080,true))
        assertEquals(720 to 720,liveInput(800,800,false))
        assertEquals(576 to 1280,liveInput(1080,2400,false))
    }
    @Test fun quickScene(){
        val c=orbitBoost(false)
        assertTrue(c.rays && c.soft && c.lighting && c.clean && c.history)
        assertEquals(Scale.SR,c.scale)
        assertFalse(c.eclipse)
    }
    @Test fun liveStrength(){
        val src=IntArray(9){0xff808080.toInt()}
        src[4]=0xff969696.toInt()
        val out=IntArray(9)
        Motion.sharpen(src,out,3,3,0)
        assertArrayEquals(src,out)
        Motion.sharpen(src,out,3,3,50)
        val medium=out[4] and 255
        Motion.sharpen(src,out,3,3,100)
        assertTrue(medium>150 && (out[4] and 255)>medium)
        assertEquals(src[0],out[0])
    }
    @Test fun staticAndCuts(){
        val a=IntArray(48*48){-1}
        val out=IntArray(a.size)
        assertFalse(Motion.midpoint(a,a,out,48,48))
        assertTrue(a.contentEquals(out))
        val b=IntArray(a.size){0xff000000.toInt()}
        assertFalse(Motion.midpoint(a,b,out,48,48))
        assertTrue(b.contentEquals(out))
        assertEquals(480 to 270,Motion.size(1920,1080))
    }
    @Test fun translation(){
        val a=IntArray(64*64){i->0xff000000.toInt() or (((i*37+i/64*19)%255)*65793)}
        val b=IntArray(a.size){a[(it-4).coerceAtLeast(0)]}
        val out=IntArray(a.size)
        assertTrue(Motion.midpoint(a,b,out,64,64))
        assertEquals(a[20*64+18],out[20*64+20])
    }
}
