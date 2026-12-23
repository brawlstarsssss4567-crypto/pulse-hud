plugins {
    id("com.android.application") version "9.2.0"
}
android {
    namespace = "ru.pulse"
    compileSdk = 37
    defaultConfig {
        applicationId = "ru.pulse.hud.native20"
        if (providers.gradleProperty("orbitPreview").orNull == "true") {
            applicationId = "ru.pulse.hud.native20.orbit33"
        }
        minSdk = 26
        targetSdk = 37
        versionCode = 330
        versionName = "3.3-orbit01"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
dependencies {
    implementation("androidx.core:core:1.16.0")
    testImplementation("junit:junit:4.13.2") }
