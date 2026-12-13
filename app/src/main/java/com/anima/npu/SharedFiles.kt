package com.anima.npu

import java.io.File

/**
 * Files two models have in common (MOSS-Image and MOSS Base share their 4.8 GB prompt reader, byte for byte).
 * A model never downloads a file another installed model already holds with the same name and checksum: its record
 * (installed.json) says "borrow:<that model's id>" instead of the checksum. When the holder is deleted, the file is
 * moved (renamed, no copying) to one model that borrows it, which then owns it. So the reader is downloaded once and
 * never deleted while a model still uses it.
 *
 * A record maps file name -> checksum or "borrow:<id>". [others]: every other model's folder and record, by id.
 * Pure file and map work, so it is tested without a phone (SharedFilesTest).
 */
object SharedFiles {
    private const val BORROW = "borrow:"

    fun isBorrowed(entry: String) = entry.startsWith(BORROW)
    private fun lenderOf(entry: String) = entry.removePrefix(BORROW)
    fun borrowEntry(lenderId: String) = BORROW + lenderId

    /** The id of a model that holds [name] with checksum [sha] (its own copy, present on disk), or null. */
    fun lender(name: String, sha: String, others: Map<String, Pair<File, Map<String, String>>>): String? =
        others.entries.firstOrNull { (_, v) -> v.second[name] == sha && File(v.first, name).isFile }?.key

    /**
     * The files a download may borrow: only those every user looks up through [resolve] (ModelStore.file). Others
     * with the same bytes (fdec.bin is Fibo's decoder too, lora_slots.json is the same for both MOSS builds) are read
     * from the model's own folder by the engines, so they are always downloaded.
     */
    private val SHAREABLE = setOf(MossReader.FILE)

    /** [lender] for a file a download may borrow, else null. */
    fun borrowable(name: String, sha: String, others: Map<String, Pair<File, Map<String, String>>>): String? =
        if (name in SHAREABLE) lender(name, sha, others) else null

    /** Where [name] is for a model with folder [ownDir] and record [own]: its own copy, or the lender's. */
    fun resolve(name: String, ownDir: File, own: Map<String, String>, others: Map<String, Pair<File, Map<String, String>>>): File? {
        val entry = own[name] ?: return File(ownDir, name).takeIf { it.isFile }
        if (!isBorrowed(entry)) return File(ownDir, name).takeIf { it.isFile }
        val (dir, rec) = others[lenderOf(entry)] ?: return null
        return File(dir, name).takeIf { it.isFile && rec[name]?.let { s -> !isBorrowed(s) } == true }
    }

    /** The checksum a record entry stands for: its own, or the lender's for a borrowed file (null: lender gone). */
    fun effectiveSha(entry: String, name: String, others: Map<String, Pair<File, Map<String, String>>>): String? =
        if (!isBorrowed(entry)) entry else others[lenderOf(entry)]?.second?.get(name)?.takeIf { !isBorrowed(it) }

    /**
     * Before the model [holderId] (folder [holderDir], record [holder]) is deleted: each of its files that another
     * model borrows moves to the first such model. Returns those models' new records (the caller writes them).
     */
    fun handOver(
        holderId: String, holderDir: File, holder: Map<String, String>,
        others: Map<String, Pair<File, Map<String, String>>>,
    ): Map<String, Map<String, String>> {
        val updated = mutableMapOf<String, MutableMap<String, String>>()
        for ((name, sha) in holder) {
            if (isBorrowed(sha)) continue
            val src = File(holderDir, name).takeIf { it.isFile } ?: continue
            val to = others.entries.firstOrNull { (id, v) -> v.second[name] == borrowEntry(holderId) && id != holderId } ?: continue
            if (!src.renameTo(File(to.value.first, name))) continue   // a failed move leaves the borrower as it was
            updated.getOrPut(to.key) { to.value.second.toMutableMap() }[name] = sha
        }
        return updated
    }

    /** Borrowed files whose lender no longer holds the checksum [wanted] names: these need their own download. */
    fun stale(own: Map<String, String>, others: Map<String, Pair<File, Map<String, String>>>, wanted: Map<String, String>): Set<String> =
        own.filter { (name, entry) -> isBorrowed(entry) && name in wanted && effectiveSha(entry, name, others) != wanted[name] }.keys
}
