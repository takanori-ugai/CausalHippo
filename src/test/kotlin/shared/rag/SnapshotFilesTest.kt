package shared.rag

import java.io.IOException
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class SnapshotFilesTest {
    @Test
    fun failedRollbackKeepsTheBackupAndRestoresOtherFiles() {
        val root = Files.createTempDirectory("rollback-test")
        try {
            val graph = Files.writeString(root.resolve("graph"), "old graph")
            val metadata = Files.writeString(root.resolve("metadata"), "old metadata")
            val failure =
                assertFailsWith<IllegalStateException> {
                    withSnapshotStaging(root) { staging ->
                        val stagedGraph = Files.writeString(staging.resolve("graph"), "new graph")
                        replaceSnapshotFiles(staging, mapOf(graph to stagedGraph, metadata to staging.resolve("missing"))) {
                            assertEquals("new graph", Files.readString(graph))
                            assertTrue(Files.notExists(metadata))
                            // Another writer occupies the removed file before initialization fails.
                            Files.createDirectory(metadata)
                            error("initialization failed")
                        }
                    }
                }
            assertEquals("initialization failed", failure.message)
            assertTrue(failure.suppressed.single() is IOException)
            assertEquals("old graph", Files.readString(graph))
            val backup =
                Files.walk(root).use { paths ->
                    paths
                        .filter(Files::isRegularFile)
                        .filter { it != graph }
                        .toList()
                        .single()
                }
            assertEquals("old metadata", Files.readString(backup))
        } finally {
            root.toFile().deleteRecursively()
        }
    }
}
