package com.youtu.graphrag.shared.graph

import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING

/** Coordinates publication and reading of a dataset's artifacts within the JVM. */
internal object DatasetArtifacts {
    private val locks = Array(64) { Any() }

    fun <T> read(
        graph: Path,
        action: () -> T,
    ): T =
        synchronized(lockFor(graph)) {
            check(!Files.exists(recoveryMarker(graph))) { "Dataset artifacts require a successful rebuild: $graph" }
            action()
        }

    /** Invalidate derived files only after a replacement graph and chunk file have been published. */
    fun invalidateCaches(
        dataset: String,
        cacheDir: Path,
        logsDir: Path,
        graphsDir: Path,
        chunksDir: Path,
    ) {
        val cache = cacheDir.resolve(dataset)
        if (Files.exists(cache)) {
            Files.walk(cache).use { files -> files.sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists) }
        }
        for (directory in listOf(logsDir, graphsDir, chunksDir)) {
            if (!Files.isDirectory(directory)) continue
            Files.newDirectoryStream(directory).use { entries ->
                for (entry in entries) {
                    val name = entry.fileName.toString()
                    if (!Files.isRegularFile(entry) || !name.startsWith("${dataset}_")) continue
                    if (directory == graphsDir && name.endsWith("_new.json")) continue
                    if (directory == chunksDir && Files.exists(graphsDir.resolve("${name.removeSuffix(".txt")}_new.json"))) continue
                    Files.deleteIfExists(entry)
                }
            }
        }
    }

    fun readPair(
        graph: Path,
        chunks: Path,
    ): Pair<ByteArray, ByteArray>? =
        read(graph) {
            if (!Files.exists(graph)) return@read null
            Files.readAllBytes(graph) to if (Files.exists(chunks)) Files.readAllBytes(chunks) else byteArrayOf()
        }

    private fun lockFor(graph: Path): Any = locks[(graph.toAbsolutePath().normalize().hashCode() and Int.MAX_VALUE) % locks.size]

    private fun recoveryMarker(graph: Path): Path = graph.resolveSibling(".${graph.fileName}.recovery-required")

    private fun replace(
        source: Path,
        target: Path,
    ) {
        Files.move(source, target, ATOMIC_MOVE, REPLACE_EXISTING)
    }

    fun publish(
        graph: Path,
        graphBytes: ByteArray,
        chunks: Path,
        chunkBytes: ByteArray,
        move: (Path, Path) -> Unit = ::replace,
        shouldPublish: () -> Boolean = { true },
    ) {
        publishFiles(graph, linkedMapOf(chunks to chunkBytes, graph to graphBytes), move, shouldPublish)
    }

    /** Stage all files first and commit the graph last. A null payload removes a previous file. */
    fun publishFiles(
        graph: Path,
        files: Map<Path, ByteArray?>,
        move: (Path, Path) -> Unit = ::replace,
        shouldPublish: () -> Boolean = { true },
    ) {
        val marker = recoveryMarker(graph.toAbsolutePath())
        synchronized(lockFor(graph)) {
            if (!shouldPublish()) return
            val staged = linkedMapOf<Path, Path?>()
            val backups = linkedMapOf<Path, Path?>()
            val changed = mutableListOf<Path>()
            val previouslyUnhealthy = Files.exists(marker)
            var retainMarker = previouslyUnhealthy
            try {
                Files.createDirectories(marker.parent)
                val ordered = files.keys.sortedBy { it == graph }
                for (path in ordered) {
                    val parent = path.toAbsolutePath().parent
                    val payload = files[path]
                    if (payload == null && Files.notExists(path)) continue
                    Files.createDirectories(parent)
                    if (Files.isDirectory(path)) throw IOException("Expected a dataset file at $path")
                    val temp = if (payload == null) null else Files.createTempFile(parent, ".artifact-", ".tmp")
                    staged[path] = temp
                    if (temp != null) Files.write(temp, payload)
                    if (path != ordered.last() && Files.exists(path)) {
                        val previous = Files.createTempFile(parent, ".previous-", ".tmp")
                        backups[path] = previous
                        Files.copy(path, previous, REPLACE_EXISTING)
                    }
                }
                if (!previouslyUnhealthy) Files.createFile(marker)
                try {
                    for ((path, temp) in staged) {
                        if (temp == null) Files.deleteIfExists(path) else move(temp, path)
                        changed.add(path)
                    }
                    retainMarker = false
                } catch (error: Exception) {
                    for (path in changed.asReversed()) {
                        val backup = backups[path]
                        try {
                            if (backup == null) Files.deleteIfExists(path) else move(backup, path)
                        } catch (rollback: Exception) {
                            backups.remove(path)
                            retainMarker = true
                            error.addSuppressed(IllegalStateException("Could not restore $path from $backup", rollback))
                        }
                    }
                    throw error
                }
            } finally {
                if (!retainMarker) Files.deleteIfExists(marker)
                (staged.values + backups.values).filterNotNull().forEach(Files::deleteIfExists)
            }
        }
    }
}
