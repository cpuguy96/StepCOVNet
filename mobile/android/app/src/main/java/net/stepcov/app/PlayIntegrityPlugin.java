package net.stepcov.app;

import android.content.Context;
import android.text.TextUtils;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.android.gms.tasks.Task;
import com.google.android.play.core.integrity.IntegrityManager;
import com.google.android.play.core.integrity.IntegrityManagerFactory;
import com.google.android.play.core.integrity.IntegrityTokenRequest;
import com.google.android.play.core.integrity.IntegrityTokenResponse;

/**
 * Native Capacitor bridge for Google Play Integrity Classic API.
 * Requests a single-use attestation token bound to the server-issued nonce.
 */
@CapacitorPlugin(name = "PlayIntegrityPlugin")
public class PlayIntegrityPlugin extends Plugin {

    @PluginMethod
    public void requestIntegrityToken(PluginCall call) {
        String nonce = call.getString("nonce");
        if (TextUtils.isEmpty(nonce)) {
            call.reject("Missing Play Integrity nonce.");
            return;
        }

        Context context = getContext();
        if (context == null) {
            call.reject("Android context is unavailable.");
            return;
        }
        Context appContext = context.getApplicationContext();
        Context integrityContext = appContext != null ? appContext : context;

        final Task<IntegrityTokenResponse> tokenTask;
        try {
            IntegrityManager integrityManager = IntegrityManagerFactory.create(integrityContext);
            IntegrityTokenRequest.Builder requestBuilder =
                IntegrityTokenRequest.builder().setNonce(nonce);

            String projectNumberRaw = integrityContext.getString(R.string.google_cloud_project_number);
            if (!TextUtils.isEmpty(projectNumberRaw)) {
                try {
                    long projectNumber = Long.parseLong(projectNumberRaw.trim());
                    if (projectNumber > 0L) {
                        requestBuilder.setCloudProjectNumber(projectNumber);
                    }
                } catch (NumberFormatException ignored) {
                    // Skip invalid project number; Play Console-linked apps do not strictly require it.
                }
            }

            tokenTask = integrityManager.requestIntegrityToken(requestBuilder.build());
        } catch (RuntimeException error) {
            String message = !TextUtils.isEmpty(error.getMessage())
                ? error.getMessage()
                : "Play Integrity attestation failed.";
            call.reject(message, error);
            return;
        }

        if (tokenTask == null) {
            call.reject("Play Integrity attestation request failed to start.");
            return;
        }

        tokenTask.addOnSuccessListener(response -> {
            String token = response != null ? response.token() : null;
            if (TextUtils.isEmpty(token)) {
                call.reject("Play Integrity returned an empty token.");
                return;
            }
            JSObject result = new JSObject();
            result.put("token", token);
            call.resolve(result);
        });

        tokenTask.addOnFailureListener(error -> {
            String message = error != null && !TextUtils.isEmpty(error.getMessage())
                ? error.getMessage()
                : "Play Integrity attestation failed.";
            call.reject(message, error);
        });

        tokenTask.addOnCanceledListener(() ->
            call.reject("Play Integrity attestation was canceled.")
        );
    }
}
