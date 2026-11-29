# SWO69 実験の再実行

リポジトリ直下の `run_experiment_swo69.sh` は、各条件を Gradle の `execute` タスクで起動する。チェックアウト中の Kotlin ソースと依存関係を使用する。

| 実験 | 条件 | 事例数 |
| --- | --- | --- |
| E0 | GraphRAG、LightRAG、PathRAG、HippoRAG、YoutuRAG × MuSiQue、Causal-Reasoning-QA、Webis | 15条件 × 30 |
| E1 | 同じ5手法・3データセットで中・弱モデルを実行。強モデルは E0 と共通 | 追加30条件 × 30 |
| E2 | MuSiQue の LightRAG で、E0 の各グラフから P0 と9種類の摂動を生成して再検索 | 10条件 × 30 |

入力は `data/*_experiment/*balanced_30.jsonl`、正解アノテーションは `data/gold_annotations/` にある。埋め込みは全条件で `nomic-embed-text`。抽出モデルは強・中・弱の順に `qwen3.8:27b`、`gemma4:e4b`、`llama3.2:3b` を使う。E1 では5手法すべてで KG 構築用のモデルだけを切り替える。全条件で回答生成を `qwen3.8:27b`、temperature 0 に固定し、上位5件の検索パッセージを共通のプロンプトに渡す。GraphRAG はローカル検索を使用する。

原稿に数値指定のない固定 seed は 42、根拠の共通上限は cl100k_base で4,000トークンとした。Faithfulness の判定にも同じ強モデルを使い、回答または根拠が空のときは 0 とする。エンティティ照合には正規化・エイリアス・部分文字列一致と、埋め込みのコサイン類似度 0.85 以上を使う。再集計で同じ照合を使うため、各条件の `entity_matches.json` を質問別の結果と一緒に保管する。

RH@5 の分母には取得件数が5件に満たない質問も含める。MuSiQue の RR と CiG は質問分解の依存関係を使い、因果 QA の RR は正例の原因→結果を照合する。EFR は構築時にパースに失敗したチャンク数を処理チャンク総数で割る。E2 では P0 を含む全条件で同じ方法で索引を復元し、P4 で説明・キーワードを除いても元の検索対象パッセージは保持する。

## モデルに接続せずに確認する

次のコマンドは条件名、事例数、抽出モデル、回答モデルを表示する。

```bash
./run_experiment_swo69.sh all --plan
```

既に実行したフェーズは、保存したグラフと質問別の回答から評価をやり直せる。以下は E2 の例。実行時に `--limit` を指定した場合は、再集計時にも同じ件数を指定する。

```bash
./run_experiment_swo69.sh e2 --analysis-only --run-dir eval_results/swo69_rerun
```

## 推論を含む実験を実行する

JDK 21 と Python 3.12 を使用する。分析用 Python 環境には `networkx pyarrow numpy scipy matplotlib` が必要。推論には上記4モデルを提供する Ollama が必要で、接続先は `OLLAMA_BASE_URL`（既定値 `http://127.0.0.1:11434`）で指定できる。

```bash
./run_experiment_swo69.sh all --run-dir eval_results/swo69_rerun
```

最初に動作を確認するには、別の出力先で各条件の先頭1件を実行する。

```bash
./run_experiment_swo69.sh all --limit 1 --run-dir eval_results/swo69_smoke_latest
```

中断後は同じコマンドで再開する。各条件の `completed.json` には実効設定、モデル名、事例 ID が入る。質問別の結果、グラフ、評価 CSV がそろった条件は推論を省略する。単独の `e2` 実行は必要な LightRAG の E0 を先に用意する。コードを更新して比較するときは新しい出力先を指定する。

各条件の `per_question/`、`kg_quality/`、`discovery_metrics/` に質問別の結果を保存する。全条件の実行後、`e0_aggregate/analysis/` に5手法の比較、`lightrag_e0_e1/analysis/` に抽出モデルを変えた相関・回帰分析、`e2/analysis/` に摂動条件の比較を出力する。

## OpenAI API で同じ条件を比較する

`run_experiment_swo69_openai.sh` は E0・E1・E2 のデータ、グラフ摂動、評価指標を共用する。推論には環境変数 `OPENAI_API_KEY` を使う。回答生成と Faithfulness の判定は全条件で `gpt-6-luna` に固定する。回答生成は reasoning effort を `none`、temperature を 0 に設定し、API に seed は送らない。グラフ摂動の乱数 seed は 42。

| 用途 | 既定モデル | 変更用環境変数 |
| --- | --- | --- |
| KG 抽出・強（E0） | `gpt-5.4` | `SWO69_STRONG_MODEL` |
| KG 抽出・中（E1） | `gpt-5.4-mini` | `SWO69_MID_MODEL` |
| KG 抽出・弱（E1） | `gpt-5.4-nano` | `SWO69_WEAK_MODEL` |
| 検索・エンティティ照合の埋め込み | `text-embedding-3-small` | `EMBEDDING_MODEL` |

```bash
# 条件確認（通信なし）
./run_experiment_swo69_openai.sh all --plan

# 本実験。中断後は同じコマンドで再開
./run_experiment_swo69_openai.sh all --run-dir eval_results/swo69_openai_rerun

# 保存した E2 の結果を再集計（通信なし）
./run_experiment_swo69_openai.sh e2 --analysis-only --run-dir eval_results/swo69_openai_rerun
```

出力先を省略したときは `eval_results/swo69_openai_<日時>/` に保存する。OpenAI 版はモデルを置き換えた比較実験なので、原稿の条件で得た結果とは出力先を分ける。
