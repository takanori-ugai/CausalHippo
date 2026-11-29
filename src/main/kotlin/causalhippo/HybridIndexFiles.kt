package causalhippo

import causalrag.causalgraph.builder.CausalGraphBuilder
import hipporag.HippoRagEngine
import hipporag.SnapshotMetadata
import hipporag.config.BaseConfig
import hipporag.embeddingmodel.LangChainEmbeddingFactory
import hipporag.legacyOpenieFile
import hipporag.validateOpenie
import hipporag.validateSnapshot
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import shared.rag.replaceSnapshotFiles
import shared.rag.withSnapshotStaging
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat

internal class HybridIndexFiles(
    val config: BaseConfig,
) {
    private val root = Path.of(config.saveDir).toAbsolutePath().normalize()
    private val llmLabel = config.llmName.replace('/', '_')
    val workingDir: Path = root.resolve("${llmLabel}_${config.embeddingModelName.replace('/', '_')}")
    private val openie = root.resolve("openie_results_ner_$llmLabel.json")
    val causalGraph: Path = workingDir.resolve("causal_graph.json")

    fun <T> withStaging(action: (HybridIndexFiles) -> T): T =
        withSnapshotStaging(root) { temp ->
            action(HybridIndexFiles(config.copy(saveDir = temp.toString(), forceIndexFromScratch = false)))
        }

    val embeddingSpace: String
        get() {
            val (provider, model) = LangChainEmbeddingFactory.embeddingIdentity(config)
            val endpoint = if (provider == "ollama") config.ollamaBaseUrl ?: config.embeddingBaseUrl else config.embeddingBaseUrl
            val digest = MessageDigest.getInstance("SHA-256").digest(endpoint.orEmpty().trimEnd('/').toByteArray())
            return "v2|$provider|$model|${HexFormat.of().formatHex(digest)}"
        }

    fun syncRestoredOpenie(engine: HippoRagEngine) {
        if (Files.isRegularFile(openie)) engine.checkpointOpenie()?.let { Files.writeString(openie, it) }
    }

    fun copyTo(destination: HybridIndexFiles) {
        copyTree(workingDir, destination.workingDir)
        copyOptional(openie, destination.openie)
    }

    fun install(
        staged: HybridIndexFiles,
        initialize: () -> Unit,
    ) {
        replaceSnapshotFiles(staged.root, mapOf(workingDir to staged.workingDir, openie to staged.openie), initialize)
    }

    fun saveSnapshot(
        rawTarget: Path,
        graph: CausalGraphBuilder,
        hippoRag: HippoRagEngine,
    ) {
        val target = checkedPath(rawTarget)
        withSnapshotStaging(target.parent) { temp ->
            val snapshot = Files.createDirectory(temp.resolve("snapshot"))
            val hippo = snapshot.resolve("hippo_working_dir")
            copyTree(workingDir, hippo)
            if (!Files.exists(hippo.resolve("graph.json"))) {
                hippoRag.writeCheckpointGraph(hippo.resolve("graph.json").toFile())
            }
            val chunks = hippoRag.validateSnapshot(hippo)
            val provenance = snapshot.resolve(openie.fileName)
            val unsaved = hippoRag.checkpointOpenie()
            if (unsaved != null) Files.writeString(provenance, unsaved) else copyOptional(openie, provenance)
            val hasOpenie = Files.isRegularFile(provenance)
            if (hasOpenie) validateOpenie(provenance, chunks)
            val (provider, model) = LangChainEmbeddingFactory.embeddingIdentity(config)
            val metadata = SnapshotMetadata(model, config.llmName, hasOpenie, provider)
            Files.writeString(snapshot.resolve("hippo_metadata.json"), Json.encodeToString(metadata))
            check(graph.save(snapshot.resolve("causal_graph.json").toString())) { "Could not save causal graph" }
            Files.writeString(snapshot.resolve("manifest.json"), Json.encodeToString(snapshotDigests(snapshot)))
            replaceSnapshotFiles(temp, mapOf(target to snapshot))
        }
    }

    fun readSnapshot(
        rawSource: Path,
        staged: HybridIndexFiles,
        hippoRag: HippoRagEngine,
    ) {
        val source = checkedPath(rawSource)
        val metadataPath = source.resolve("hippo_metadata.json")
        val manifest = source.resolve("manifest.json")
        require(!Files.exists(metadataPath) || Files.isRegularFile(manifest)) { "Missing CausalHippo snapshot manifest: $source" }
        if (Files.isRegularFile(manifest)) {
            val expected = Json.decodeFromString<Map<String, String>>(Files.readString(manifest))
            require(expected == snapshotDigests(source)) { "CausalHippo snapshot artifacts do not match the manifest: $source" }
        }
        val nested = source.resolve("hippo_working_dir")
        val hippo = if (Files.isDirectory(nested)) nested else source
        require(Files.isDirectory(hippo)) { "Snapshot not found: $source" }
        copyTree(hippo, staged.workingDir)
        val metadata = metadataPath.takeIf(Files::isRegularFile)?.let { Json.decodeFromString<SnapshotMetadata>(Files.readString(it)) }
        val causalFile = source.resolve("causal_graph.json")
        val graphEncoder = graphEmbeddingIdentity(causalFile)
        val savedEncoder = metadata?.let { it.embeddingProvider to it.embeddingModelName } ?: graphEncoder
        val chunks = hippoRag.validateSnapshot(staged.workingDir, verifyEncoder = true, savedEncoder = savedEncoder)
        Files.copy(causalFile, staged.causalGraph, StandardCopyOption.REPLACE_EXISTING)
        val provenance =
            when {
                metadata == null -> {
                    legacyOpenieFile(source, openie.fileName)
                }

                metadata.hasOpenie -> {
                    source.resolve("openie_results_ner_${metadata.llmName.replace('/', '_')}.json").also {
                        require(it.parent == source) { "Invalid snapshot OpenIE file name" }
                    }
                }

                else -> {
                    null
                }
            }
        if (provenance != null) {
            validateOpenie(provenance, chunks)
            Files.copy(provenance, staged.openie, StandardCopyOption.REPLACE_EXISTING)
        }
    }

    private fun graphEmbeddingIdentity(graph: Path): Pair<String, String>? {
        // Earlier hybrid snapshots recorded the shared encoder only in the causal graph.
        val saved = Json.parseToJsonElement(Files.readString(graph)).jsonObject["embeddingSpace"] as? JsonPrimitive ?: return null
        val parts = saved.content.split('|')
        if (parts.size == 4 && parts.first() == "v2") {
            require(saved.content == embeddingSpace) { "Snapshot embedding endpoint or model differs" }
            return parts[1] to parts[2]
        }
        if (parts.size != 3) return null
        val (provider, model, ollamaModel) = parts
        val encoder =
            config.copy(
                embeddingProvider = provider,
                embeddingModelName = model,
                ollamaEmbeddingModelName = ollamaModel.takeUnless { it == "null" },
            )
        return LangChainEmbeddingFactory.embeddingIdentity(encoder)
    }

    private fun snapshotDigests(snapshot: Path): Map<String, String> =
        Files.walk(snapshot).use { files ->
            files
                .filter { Files.isRegularFile(it) && it != snapshot.resolve("manifest.json") }
                .sorted()
                .toList()
                .associate { path ->
                    val digest = MessageDigest.getInstance("SHA-256")
                    Files.newInputStream(path).use { stream ->
                        val buffer = ByteArray(8192)
                        while (true) {
                            val count = stream.read(buffer)
                            if (count == -1) break
                            digest.update(buffer, 0, count)
                        }
                    }
                    snapshot.relativize(path).toString().replace(java.io.File.separatorChar, '/') to
                        HexFormat.of().formatHex(digest.digest())
                }
        }

    private fun checkedPath(path: Path): Path {
        val canonical = path.toFile().canonicalFile.toPath()
        for (active in listOf(workingDir, openie)) {
            val live = active.toFile().canonicalFile.toPath()
            require(!canonical.startsWith(live) && !live.startsWith(canonical)) {
                "Snapshot overlaps live CausalHippo artifacts: $canonical"
            }
        }
        return canonical
    }

    private fun copyTree(
        source: Path,
        target: Path,
    ) {
        Files.createDirectories(target)
        if (!Files.exists(source)) return
        Files.walk(source).use { entries ->
            entries.forEach { entry ->
                val destination = target.resolve(source.relativize(entry))
                if (Files.isDirectory(entry)) {
                    Files.createDirectories(destination)
                } else {
                    Files.copy(entry, destination, StandardCopyOption.REPLACE_EXISTING)
                }
            }
        }
    }

    private fun copyOptional(
        source: Path,
        target: Path,
    ) {
        if (Files.isRegularFile(source)) Files.copy(source, target, StandardCopyOption.REPLACE_EXISTING)
    }
}
