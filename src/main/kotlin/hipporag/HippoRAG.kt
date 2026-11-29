package hipporag

import hipporag.config.BaseConfig
import hipporag.embeddingmodel.LangChainEmbeddingFactory
import hipporag.embeddingstore.EmbeddingStore
import hipporag.graph.SimpleGraph
import hipporag.utils.OpenieResults
import hipporag.utils.QuerySolution
import hipporag.utils.computeMdHashId
import hipporag.utils.jsonWithDefaults
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.Serializable
import shared.config.CommonRagConfigLoader
import shared.rag.CommonRag
import tools.jackson.core.type.TypeReference
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.util.Comparator

@Serializable
private data class SnapshotMetadata(
    val embeddingModelName: String,
    val llmName: String,
    val hasOpenie: Boolean,
    val embeddingProvider: String? = null,
)

data class QueryParam(
    val mode: String = "graph",
    val topK: Int = 5,
    val includeAnswer: Boolean = true,
)

class HippoRAG(
    private var hippoRag: HippoRag,
) : CommonRag<QueryParam, QuerySolution> {
    private var config: BaseConfig = hippoRag.globalConfig.copy()
    private val indexMutex = Mutex()
    private val objectMapper = jacksonObjectMapper()

    constructor(
        config: BaseConfig = BaseConfig(),
        saveDir: String? = null,
        llmModelName: String? = null,
        llmBaseUrl: String? = null,
        embeddingModelName: String? = null,
        embeddingBaseUrl: String? = null,
    ) : this(
        HippoRag(
            initialConfig =
                config.copy().apply {
                    saveDir?.let { this.saveDir = it }
                    llmModelName?.let { this.llmName = it }
                    llmBaseUrl?.let { this.llmBaseUrl = it }
                    embeddingModelName?.let { this.embeddingModelName = it }
                    embeddingBaseUrl?.let { this.embeddingBaseUrl = it }
                },
        ),
    )

    companion object {
        fun fromCommonConfig(configPath: String): HippoRAG {
            val commonConfig = CommonRagConfigLoader.load(configPath)
            return HippoRAG(commonConfig.toHippoBaseConfig())
        }
    }

    override fun upsert(data: String) = runBlocking { aupsert(data) }

    override fun upsert(data: Collection<String>) = runBlocking { aupsert(data) }

    override suspend fun aupsert(data: String) = aupsert(listOf(data))

    override suspend fun aupsert(data: Collection<String>) =
        indexMutex.withLock {
            val documents = normalizeDocuments(data)
            if (documents.isNotEmpty()) hippoRag.index(documents)
        }

    override fun drop() = runBlocking { adrop() }

    override suspend fun adrop() =
        indexMutex.withLock {
            deleteDirectory(workingDir())
            Files.deleteIfExists(openIeResultsPath())
            reinitialize()
        }

    override fun saveGraph(path: String) = runBlocking { asaveGraph(path) }

    override suspend fun asaveGraph(path: String) =
        indexMutex.withLock {
            require(path.isNotBlank()) { "path must not be blank" }
            val target =
                Path
                    .of(path)
                    .toFile()
                    .canonicalFile
                    .toPath()
            val working = workingDir()
            val openie = openIeResultsPath()
            requireDisjoint(target, working)
            requireDisjoint(target, openie)

            Files.createDirectories(target.parent)
            withSnapshotStaging(target.parent) { staging ->
                val snapshot = Files.createDirectory(staging.resolve("snapshot"))
                copyDirectory(working, snapshot.resolve("working_dir"))
                val stagedGraph = snapshot.resolve("working_dir/graph.json")
                if (Files.notExists(stagedGraph)) hippoRag.writeCheckpointGraph(stagedGraph.toFile())
                val chunks = validateSnapshot(snapshot.resolve("working_dir"))
                val provenance = hippoRag.checkpointOpenie()
                val targetOpenie = snapshot.resolve(openie.fileName)
                if (provenance != null) {
                    Files.writeString(targetOpenie, provenance)
                } else if (Files.isRegularFile(openie)) {
                    Files.copy(openie, targetOpenie)
                }
                val hasOpenie = Files.isRegularFile(targetOpenie)
                if (hasOpenie) validateOpenie(targetOpenie, chunks)
                val (provider, model) = LangChainEmbeddingFactory.embeddingIdentity(config)
                val metadata = SnapshotMetadata(model, config.llmName, hasOpenie, provider)
                Files.writeString(
                    snapshot.resolve("snapshot.json"),
                    jsonWithDefaults {}.encodeToString(SnapshotMetadata.serializer(), metadata),
                )
                publishSnapshot(staging, mapOf(target to snapshot))
            }
        }

    override fun loadGraph(path: String) = runBlocking { aloadGraph(path) }

    override suspend fun aloadGraph(path: String) =
        indexMutex.withLock {
            require(path.isNotBlank()) { "path must not be blank" }
            val source =
                Path
                    .of(path)
                    .toFile()
                    .canonicalFile
                    .toPath()
            val working = workingDir()
            val openie = openIeResultsPath()
            requireDisjoint(source, working)
            requireDisjoint(source, openie)
            val sourceWorking = source.resolve("working_dir").takeIf(Files::isDirectory) ?: source
            require(Files.isDirectory(sourceWorking)) { "HippoRAG snapshot directory not found: $sourceWorking" }
            requireDisjoint(sourceWorking, working)

            withSnapshotStaging(working.parent) { staging ->
                val stagedWorking = staging.resolve("working_dir")
                copyDirectory(sourceWorking, stagedWorking)
                val metadataFile = source.resolve("snapshot.json")
                val metadata =
                    if (Files.exists(metadataFile)) {
                        jsonWithDefaults { ignoreUnknownKeys = true }.decodeFromString(
                            SnapshotMetadata.serializer(),
                            Files.readString(metadataFile),
                        )
                    } else {
                        null
                    }
                val chunks = validateSnapshot(stagedWorking, verifyEncoder = true, metadata = metadata)
                val sourceOpenie =
                    when {
                        metadata?.hasOpenie == true -> {
                            source.resolve(openieFileName(metadata.llmName)).also {
                                require(it.parent == source) { "Invalid snapshot OpenIE file name" }
                            }
                        }

                        metadata != null -> {
                            null
                        }

                        sourceWorking == source -> {
                            source.resolve(openie.fileName).takeIf(Files::isRegularFile)
                        }

                        else -> {
                            legacyOpenieFile(source, openie.fileName)
                        }
                    }
                val stagedOpenie =
                    sourceOpenie?.let {
                        validateOpenie(it, chunks)
                        Files.copy(it, staging.resolve(openie.fileName))
                    }
                publishSnapshot(staging, mapOf(working to stagedWorking, openie to stagedOpenie)) {
                    reinitialize(forceIndexFromScratch = false)
                }
            }
        }

    private fun legacyOpenieFile(
        source: Path,
        expectedName: Path,
    ): Path? {
        source.resolve(expectedName).takeIf(Files::isRegularFile)?.let { return it }
        return Files.newDirectoryStream(source, "openie_results_ner_*.json").use { files ->
            val matches = files.filter(Files::isRegularFile)
            require(matches.size <= 1) { "Ambiguous OpenIE files in legacy HippoRAG snapshot: $source" }
            matches.singleOrNull()
        }
    }

    private fun validateOpenie(
        path: Path,
        chunks: Set<String>,
    ) {
        val results = jsonWithDefaults { ignoreUnknownKeys = true }.decodeFromString(OpenieResults.serializer(), Files.readString(path))
        val covered = results.docs.mapTo(mutableSetOf()) { computeMdHashId(it.passage, "chunk-") }
        require(covered.containsAll(chunks)) { "Incomplete OpenIE provenance for snapshot passages: $path" }
    }

    private fun requireDisjoint(
        first: Path,
        second: Path,
    ) {
        val a = first.toFile().canonicalFile.toPath()
        val b = second.toFile().canonicalFile.toPath()
        require(!a.startsWith(b) && !b.startsWith(a)) { "HippoRAG snapshot overlaps the live index: $first" }
    }

    private fun validateSnapshot(
        path: Path,
        verifyEncoder: Boolean = false,
        metadata: SnapshotMetadata? = null,
    ): Set<String> {
        val graph = SimpleGraph.load(path.resolve("graph.json").toFile(), strict = true)
        val (chunks, chunkDimension) = EmbeddingStore.validateFile(path.resolve("chunk_embeddings/vdb_chunk.json").toFile(), "chunk")
        val (entities, entityDimension) = EmbeddingStore.validateFile(path.resolve("entity_embeddings/vdb_entity.json").toFile(), "entity")
        val (facts, factDimension) = EmbeddingStore.validateFile(path.resolve("fact_embeddings/vdb_fact.json").toFile(), "fact")
        val dimensions = listOfNotNull(chunkDimension, entityDimension, factDimension).toSet()
        require(dimensions.size <= 1) { "HippoRAG snapshot has inconsistent embedding dimensions: $path" }
        if (verifyEncoder && dimensions.isNotEmpty()) {
            val compatible =
                when {
                    metadata == null -> {
                        true
                    }

                    metadata.embeddingProvider == null -> {
                        metadata.embeddingModelName == config.embeddingModelName
                    }

                    else -> {
                        (metadata.embeddingProvider to metadata.embeddingModelName) ==
                            LangChainEmbeddingFactory.embeddingIdentity(config)
                    }
                }
            require(compatible) {
                "HippoRAG snapshot embedding model differs from the active model"
            }
            val expected = hippoRag.checkpointEmbeddingDimension()
            require(expected == null || dimensions.single() == expected) {
                "HippoRAG snapshot embeddings are incompatible with the active encoder: $path"
            }
        }
        graph.validateEmbeddingIds(chunks, entities, facts.isNotEmpty())
        return chunks
    }

    private fun withSnapshotStaging(
        directory: Path,
        action: (Path) -> Unit,
    ) {
        val staging = Files.createTempDirectory(directory, ".hipporag-snapshot-")
        try {
            action(staging)
        } finally {
            // If rollback itself failed, keep the backup so the prior index can be recovered.
            val hasBackup = Files.list(staging).use { paths -> paths.anyMatch { it.fileName.toString().startsWith("previous-") } }
            if (!hasBackup) deleteDirectory(staging)
        }
    }

    private fun publishSnapshot(
        staging: Path,
        replacements: Map<Path, Path?>,
        initialize: () -> Unit = {},
    ) {
        val previous = mutableMapOf<Path, Path>()
        val published = mutableListOf<Path>()
        try {
            replacements.entries.forEachIndexed { index, (target, replacement) ->
                if (Files.exists(target)) {
                    val backup = staging.resolve("previous-$index")
                    Files.move(target, backup)
                    previous[target] = backup
                }
                if (replacement != null) {
                    Files.move(replacement, target)
                    published.add(target)
                }
            }
            initialize()
        } catch (failure: Exception) {
            for (target in replacements.keys.reversed()) {
                try {
                    if (target in published) deleteDirectory(target)
                    previous[target]?.let { Files.move(it, target) }
                } catch (rollbackFailure: Exception) {
                    failure.addSuppressed(rollbackFailure)
                }
            }
            throw failure
        }
        previous.values.forEach(::deleteDirectory)
    }

    override fun inspectGraph(): Map<String, Any?> = runBlocking { ainspectGraph() }

    override suspend fun ainspectGraph(): Map<String, Any?> = indexMutex.withLock { inspectGraphFromDisk() }

    private fun inspectGraphFromDisk(): Map<String, Any?> {
        val graphPath = workingDir().resolve("graph.json")
        if (!Files.exists(graphPath) || !Files.isRegularFile(graphPath)) {
            return emptyGraphInspection()
        }

        val payloadType = object : TypeReference<Map<String, Any?>>() {}
        val payload = objectMapper.readValue(graphPath.toFile(), payloadType)
        val nodes = payload["vertices"] as? List<*> ?: emptyList<Any?>()
        val edges = payload["edges"] as? List<*> ?: emptyList<Any?>()
        return mapOf(
            "nodes" to nodes,
            "edges" to edges,
            "metadata" to
                mapOf(
                    "nodeCount" to nodes.size,
                    "edgeCount" to edges.size,
                    "directed" to (payload["directed"] as? Boolean ?: false),
                ),
        )
    }

    override fun query(
        query: String,
        param: QueryParam,
    ): QuerySolution = runBlocking { aquery(query, param) }

    override suspend fun aquery(
        query: String,
        param: QueryParam,
    ): QuerySolution =
        indexMutex.withLock {
            val topK = param.topK.coerceAtLeast(1)
            val useDpr =
                when (val mode = param.mode.lowercase()) {
                    "graph", "hippo" -> false
                    "dpr" -> true
                    else -> throw IllegalArgumentException("Unsupported HippoRAG query mode '$mode'. Use one of: graph, dpr.")
                }
            val queries = listOf(query)
            val retrieval =
                if (useDpr) {
                    hippoRag.retrieveDpr(
                        queries,
                        numToRetrieve = topK,
                    )
                } else {
                    hippoRag.retrieve(queries, numToRetrieve = topK)
                }
            val solution = retrieval.first.single()
            if (!param.includeAnswer) return@withLock solution

            val evidence = listOf(solution)
            val qaResult = if (useDpr) hippoRag.ragQaDprWithSolutions(evidence) else hippoRag.ragQaWithSolutions(evidence)
            qaResult.solutions.single()
        }

    private fun reinitialize(forceIndexFromScratch: Boolean = config.forceIndexFromScratch) {
        val replacement = HippoRag(initialConfig = config.copy(forceIndexFromScratch = forceIndexFromScratch))
        hippoRag = replacement
        config = replacement.globalConfig.copy()
    }

    private fun normalizeDocuments(data: Collection<String>): List<String> =
        data
            .map { it.trim() }
            .filter { it.isNotBlank() }

    private fun workingDir(): Path {
        val llmLabel = config.llmName.replace("/", "_")
        val embeddingLabel = config.embeddingModelName.replace("/", "_")
        return Path.of(config.saveDir, "${llmLabel}_$embeddingLabel").toAbsolutePath().normalize()
    }

    private fun openieFileName(llmName: String): String = "openie_results_ner_${llmName.replace("/", "_")}.json"

    private fun openIeResultsPath(): Path = Path.of(config.saveDir, openieFileName(config.llmName)).toAbsolutePath().normalize()

    private fun copyDirectory(
        source: Path,
        target: Path,
    ) {
        Files.walk(source).use { stream ->
            stream.forEach { from ->
                val relative = source.relativize(from)
                val to = target.resolve(relative.toString())
                if (Files.isDirectory(from)) {
                    Files.createDirectories(to)
                } else {
                    Files.createDirectories(to.parent)
                    Files.copy(
                        from,
                        to,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.COPY_ATTRIBUTES,
                    )
                }
            }
        }
    }

    private fun deleteDirectory(path: Path) {
        if (!Files.exists(path)) return
        val normalized = path.toAbsolutePath().normalize()
        require(normalized.nameCount > 1) { "Refusing to delete unsafe path: $normalized" }
        Files.walk(normalized).use { stream ->
            stream
                .sorted(Comparator.reverseOrder())
                .forEach { Files.deleteIfExists(it) }
        }
    }

    private fun emptyGraphInspection(): Map<String, Any?> =
        mapOf(
            "nodes" to emptyList<Map<String, Any?>>(),
            "edges" to emptyList<Map<String, Any?>>(),
            "metadata" to
                mapOf(
                    "nodeCount" to 0,
                    "edgeCount" to 0,
                    "directed" to config.isDirectedGraph,
                ),
        )
}
