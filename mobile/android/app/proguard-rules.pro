# Preserve line numbers for Play Console crash reports and runtime annotations for Capacitor
-keepattributes *Annotation*,SourceFile,LineNumberTable,Signature,InnerClasses,EnclosingMethod

# App entrypoints and custom native Capacitor plugin
-keep public class net.stepcov.app.MainActivity { *; }
-keep public class net.stepcov.app.PlayIntegrityPlugin { *; }

# Capacitor core plugins, annotations, and WebView JavaScript bridge
-keep @com.getcapacitor.annotation.CapacitorPlugin public class * { *; }
-keep public class * extends com.getcapacitor.Plugin { *; }
-keep @interface com.getcapacitor.annotation.** { *; }
-keep @interface com.getcapacitor.PluginMethod { *; }
-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}

# Bundled Capacitor plugins and supporting native libs (reflection & Kotlin safety)
-keep class com.capacitorjs.plugins.** { *; }
-keep class com.getcapacitor.community.keepawake.** { *; }
-keep class io.capawesome.capacitorjs.plugins.filepicker.** { *; }
-keep class io.ionic.libs.** { *; }

# Google Play Integrity API models and IPC callbacks
-keep class com.google.android.play.core.integrity.** { *; }
-keep class com.google.android.play.integrity.** { *; }

