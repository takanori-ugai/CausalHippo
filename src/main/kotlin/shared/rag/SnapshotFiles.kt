package shared.rag

import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

private const val GENERATION_POINTER = "causalrag-current"

internal fun resolveSnapshotGeneration(root: Path): Path {
    val pointer = root.resolve(GENERATION_POINTER)
    if (Files.notExists(pointer)) return root // Legacy layout
    val name = Files.readString(pointer)
    require(name.startsWith(".causalrag-") && Path.of(name).fileName.toString() == name) { "Invalid snapshot generation" }
    return root.resolve(name)
}

internal fun publishSnapshotGeneration(
    root: Path,
    write: (Path) -> Unit,
) {
    Files.createDirectories(root)
    val generation = Files.createTempDirectory(root, ".causalrag-")
    try {
        write(generation)
        val pointer = Files.writeString(generation.resolve("pointer.tmp"), generation.fileName.toString())
        Files.move(pointer, root.resolve(GENERATION_POINTER), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch (failure: Exception) {
        deleteTree(generation)
        throw failure
    }
    // Readers may still hold the previous generation after publication.
}

internal fun publishSnapshotFiles(
    root: Path,
    names: List<String>,
    write: (Path) -> Unit,
) {
    withSnapshotStaging(root) { staging ->
        write(staging)
        val replacements = names.associate { root.resolve(it) to staging.resolve(it) }
        for ((target, staged) in replacements) {
            require(Files.isRegularFile(staged)) { "Missing staged snapshot file: $staged" }
            require(!Files.exists(target) || Files.isRegularFile(target)) { "Invalid snapshot file: $target" }
            Files.createDirectories(target.toAbsolutePath().parent)
        }
        replaceSnapshotFiles(staging, replacements)
    }
}

internal fun <T> withSnapshotStaging(
    parent: Path,
    action: (Path) -> T,
): T {
    Files.createDirectories(parent)
    val directory = Files.createTempDirectory(parent, ".rag-snapshot-")
    try {
        return action(directory)
    } finally {
        // Retain previous files if rollback itself could not restore them.
        val hasBackups =
            Files.list(directory).use { entries ->
                entries.anyMatch { it.fileName.toString().startsWith(".previous-") }
            }
        if (!hasBackups) deleteTree(directory)
    }
}

internal fun replaceSnapshotFiles(
    staging: Path,
    replacements: Map<Path, Path>,
    initialize: () -> Unit = {},
) {
    val backups = mutableMapOf<Path, Path>()
    val published = mutableListOf<Path>()
    try {
        replacements.entries.forEachIndexed { index, (target, staged) ->
            if (Files.exists(target)) {
                val backup = staging.resolve(".previous-$index")
                Files.move(target, backup)
                backups[target] = backup
            }
            if (Files.exists(staged)) {
                Files.move(staged, target)
                published.add(target)
            }
        }
        initialize()
    } catch (failure: Exception) {
        replacements.keys.reversed().forEach { target ->
            try {
                if (target in published) deleteTree(target)
                backups[target]?.let { Files.move(it, target) }
            } catch (rollback: Exception) {
                failure.addSuppressed(rollback)
            }
        }
        throw failure
    }
    backups.values.forEach { runCatching { deleteTree(it) } }
}

private fun deleteTree(path: Path) {
    if (!Files.exists(path)) return
    Files.walk(path).use { files -> files.sorted(Comparator.reverseOrder()).forEach { Files.deleteIfExists(it) } }
}
