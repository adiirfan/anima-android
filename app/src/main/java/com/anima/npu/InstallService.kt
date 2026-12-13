package com.anima.npu

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** (title, text) of the download notification for the models downloading now: (model title, its status) each. */
fun installText(running: List<Pair<String, String>>): Pair<String, String> = when (running.size) {
    0 -> "Finishing downloads" to ""
    1 -> "Downloading ${running[0].first}" to running[0].second
    else -> "Downloading ${running.size} models" to running.joinToString(" · ") { "${it.first}: ${it.second}" }
}

/**
 * Keeps the app awake while models download. Android's download service fetches the files on its own, but the
 * check and the swap that follow run in the app ([Installer]); without a running service Android freezes the app
 * as soon as it leaves the screen, and those steps then wait, files left as ".part", until the app is opened again.
 * Started by [Installer.start] (always from a screen); stops itself when no download is running.
 */
class InstallService : Service() {
    companion object {
        private const val CH = "downloads"
        private const val ID = 2

        fun kick(ctx: Context) {
            runCatching { ctx.startForegroundService(Intent(ctx, InstallService::class.java)) }
                .onFailure { Log.w("install", "could not start the download keeper: ${it.message}") }
        }
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var loop: kotlinx.coroutines.Job? = null
    private lateinit var nm: NotificationManager

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH, "Model downloads", NotificationManager.IMPORTANCE_LOW))
    }

    private fun note(): Notification {
        val running = Installer.tasks.values.filter { it.running }
        val (title, text) = installText(running.map { t ->
            (runCatching { ModelStore.byId(t.storeId).title }.getOrDefault(t.storeId)) to t.status
        })
        val one = running.singleOrNull()
        return Notification.Builder(this, CH).setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(title).setContentText(text).setOngoing(true).setOnlyAlertOnce(true)
            .setProgress(1000, ((one?.fraction ?: 0f) * 1000).toInt(), one == null)
            .setContentIntent(PendingIntent.getActivity(this, 0,
                Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE))
            .build()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (android.os.Build.VERSION.SDK_INT >= 29) startForeground(ID, note(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(ID, note())
        if (loop?.isActive != true) loop = scope.launch {
            try {
                delay(500)   // the task that kicked this service is registered before the kick; a short grace anyway
                while (Installer.running) {
                    nm.notify(ID, note())
                    delay(1000)
                }
            } finally {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() { scope.cancel(); super.onDestroy() }
}
