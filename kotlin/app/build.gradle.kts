plugins {
    id("com.android.application") version "8.9.2"
    id("org.jetbrains.kotlin.android") version "2.1.21"
}
android {
    namespace = "ru.pulse"
    compileSdk = 35
    defaultConfig {
        applicationId = "ru.pulse.hud.native20"
        minSdk = 26
        targetSdk = 35
        versionCode = 200
        versionName = "2.0-alpha01"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
dependencies { testImplementation("junit:junit:4.13.2") }
