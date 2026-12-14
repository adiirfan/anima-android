package com.anima.npu

/**
 * The Stop button for the picture being drawn now. The AI-chip engines end before their next step; a graphics-chip
 * program in progress is ended at once. The queue marks the job Cancelled.
 */
object DrawStop {
    /** Tells the native engines (replaced in tests, where the native library is not loaded). */
    internal var native: (Boolean) -> Unit = { Engine.stopDrawing(it) }

    @Volatile private var drawing: String? = null
    @Volatile private var stoppedJob: String? = null
    @Volatile private var proc: Process? = null

    /** Job [id] starts drawing: nothing is stopped. */
    fun begin(id: String) {
        stoppedJob = null
        native(false)
        drawing = id
    }

    /** The drawing ended (finished, failed or stopped). */
    fun end() { drawing = null; stoppedJob = null; proc = null }

    /** Stops job [id] if it is the one drawing now; otherwise nothing happens. */
    fun stop(id: String) {
        if (drawing != id) return
        stoppedJob = id
        native(true)
        proc?.destroy()
    }

    fun stopped(id: String) = stoppedJob == id

    /** Throws "stopped" when the picture being drawn was stopped: for the steps between the engines' own checks. */
    fun check() { if (drawing != null && stoppedJob == drawing) error("stopped") }

    /** The graphics-chip program running for the drawing now (null when it ends): Stop ends it. */
    fun watch(p: Process?) {
        proc = p
        if (p != null && drawing != null && stoppedJob == drawing) p.destroy()
    }
}
