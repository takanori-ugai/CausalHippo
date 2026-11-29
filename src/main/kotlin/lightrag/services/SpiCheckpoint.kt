package lightrag.services

import lightrag.utils.writeStorageFileAtomically
import shared.rag.spi.persistence.PersistenceSession
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.DigestInputStream
import java.security.MessageDigest
import java.util.HexFormat

/** Publish the manifest last so readers of either generation can finish, including across processes. */
internal suspend fun saveSpiCheckpoint(
    session: PersistenceSession,
    path: String,
) {
    val root = session.resolveCheckpointPath(path)
    Files.createDirectories(root)
    val staged = Files.createTempDirectory(root, ".staging-")
    try {
        val snapshot = session.checkpoint(staged.toString())
        val objects = Files.createDirectories(root.resolve("lightrag-objects"))

        fun publish(relative: String): String {
            val file = staged.resolve(relative)
            val digest = MessageDigest.getInstance("SHA-256")
            DigestInputStream(Files.newInputStream(file), digest).use { it.transferTo(java.io.OutputStream.nullOutputStream()) }
            val name = HexFormat.of().formatHex(digest.digest()) + ".json"
            val target = objects.resolve(name)
            Files.move(file, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            return "lightrag-objects/$name"
        }

        val manifest =
            snapshot.copy(
                graph = snapshot.graph.map { it.copy(payloadPath = publish(it.payloadPath)) },
                vector = snapshot.vector.map { it.copy(payloadPath = publish(it.payloadPath)) },
                kv = snapshot.kv.map { it.copy(payloadPath = publish(it.payloadPath)) },
                artifacts = snapshot.artifacts.map { it.copy(payloadPath = publish(it.payloadPath)) },
            )
        writeStorageFileAtomically(root.resolve("manifest.json").toFile(), jacksonObjectMapper().writeValueAsString(manifest))
    } finally {
        staged.toFile().deleteRecursively()
    }
}
