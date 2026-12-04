# Keep JavascriptInterface bridge methods exposed to WebView
-keepattributes *Annotation*,JavascriptInterface
-keepclassmembers class com.unino.app.MainActivity$UninoNativeBridge {
    @android.webkit.JavascriptInterface <methods>;
    public *;
}
-keep class com.unino.app.MainActivity$UninoNativeBridge { *; }
-keep class com.unino.app.UninoFirebaseMessagingService { *; }

# Keep Capacitor plugins & bridge reflection targets
-keep class com.getcapacitor.** { *; }
-keep @com.getcapacitor.annotation.CapacitorPlugin class * { *; }
-keepclassmembers class * {
    @com.getcapacitor.PluginMethod <methods>;
}
