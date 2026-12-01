
# QuantAlloc

日本株・米国株の資産配分を最適化し、市場ベンチマークと運用成績を比較する定量分析アプリです。Pythonを中心に、一部の計算をRustで高速化しています。

開発版：v0.31（ポートフォリオの採点）

## 主な機能

- 最小分散・最大シャープレシオ・リスク均等配分・ブラック・リッターマン・階層型リスクパリティ（HRP）による資産配分
- 時系列バックテストとTOPIX比較（収益率・リスク・売買コスト）
- 共分散推定、損失リスク・ストレス・感応度分析
- Streamlitでの戦略比較、条件変更、グラフ表示
- 分析結果のZIP保存、整合性検証、再計算

## 分析条件

初期設定は日本株10銘柄、学習期間504営業日、リバランス間隔63営業日、売買コスト10bpsです。ベンチマークにはTOPIX連動ETF（1306.T）を使用します。空売り・レバレッジは使用しません。

実験用のStreamlit画面では、固定のサンプル銘柄で株価取得期間、学習期間、リバランス間隔、売買コストを変えて検証できます。4戦略比較・感応度分析・ZIP保存に対応しています。取得期間は両端を含み、実際の評価期間は結果に表示します。

## 実行方法

Python 3.10以降を使用します。

```bash
python -m pip install -r requirements.txt

# 分析結果をグラフとして保存
python main.py

# ブラウザで分析
python -m streamlit run app.py

# テスト
python -m pytest -q
```

### Webフロントエンド

Vercel版では、デプロイ環境で株価取得・分析・グラフ表示までの流れを確認できます。画面はReact・TypeScript・CSSで構成し、Python APIがデータ取得と分析を担当します。

東証銘柄はJPXの上場銘柄一覧、米国銘柄はYahoo Financeを使って、社名や銘柄コードで検索できます。市場ごとに検索結果から1〜15銘柄を選べます。日本株はTOPIX連動ETF（`1306.T`）、米国株はS&P 500連動ETF（`VOO`）と現地通貨ベースで比較します。

Equal Weightは選択期間を、株価のある銘柄の均等配分で開始します。途中で株価が付き始めた銘柄は、最初の終値を確認した後の評価から加え、全体を再び均等配分します。学習が必要な戦略は評価開始前の株価も取得し、必要な学習期間を確保できる日から評価します。学習履歴が足りない場合はEqual Weightの参考結果を表示します。共通評価が126営業日未満、または評価期間内に欠損日がある場合は、期間リターンと最大ドローダウンを表示し、年率指標とシャープレシオは表示しません。

採点は共通評価期間の年率リターン、年率ボラティリティ、シャープレシオ、最大ドローダウンを各25点で評価します。ベンチマークより良ければ25点、同等なら12.5点、下回れば0点です。同等の範囲は0.1パーセントポイント以内、シャープレシオは0.01以内です。短期・欠損・未算出の指標がある場合や、選択した戦略や銘柄構成で分析できなかった場合は採点を保留します。

Node.js 20.19以降（20系）または22.12以降が必要です。Pythonの依存を上記の手順でインストールした上で、リポジトリのルートから2つのターミナルで起動します。

```bash
# ターミナル1
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# ターミナル2
cd frontend
npm ci
npm run dev
```

画面は http://127.0.0.1:5173/ 、API仕様は http://127.0.0.1:8000/docs です。フロントエンドは `npm run build` で型検査とビルドを実行できます。

### Vercelでのデプロイ

GitHubからQuantAllocをインポートし、Root Directoryをリポジトリのルート（`.`）にします。`vercel.json` の設定でReactをビルドし、FastAPIと同じURLで配信します。プレビューで画面を開き、「分析を実行」を押してTOPIXとの比較結果が表示されることを確認します。

## Rustによる高速化（任意）

Pythonがデータ取得・最適化・結果表示を担当し、Rustが保有期間の損益と保有比率の変化を計算します。Rustがなくても動作します。最大シャープレシオ最適化には解析的な勾配を使用します。

Rustツールチェーンを導入済みの場合：

```bash
python -m pip install "maturin>=1.10,<2"
python -m maturin build --release --manifest-path rust/Cargo.toml --out dist
python -m pip install dist/*.whl

# Rustとの数値一致テスト
QUANTALLOC_ENGINE=rust python -m pytest -q tests/test_fast_backend.py tests/test_backtest.py

# 処理速度の比較
python -m benchmarks.holding_kernel
```

実行エンジンは環境変数 `QUANTALLOC_ENGINE` で `auto`（標準）・`python`・`rust` を選択できます。高速化率は処理内容や環境に依存します。

## プロセス並列化と階層型最適化

感応度分析では、学習期間・リバランス間隔が異なるバックテストを別プロセスで実行できます。売買コストだけ違う条件では既存の計算結果を再利用します。画面の「感応度分析のプロセス数」で1（標準）・2・4を選べます。メモリ使用量とプロセス起動時間が増えるため、少数銘柄では遅くなる場合もあります。

HRPは銘柄間の相関に基づく階層的クラスタリングと再帰的な配分計算を使用します。業種分類による階層化ではありません。過去の学習期間のみで計算し、空売りは行いません。従来の最適化とは異なる戦略で、将来の運用成績の改善を保証しません。

Pythonから利用する場合：

```python
from src.sensitivity import run_parameter_sensitivity

result = run_parameter_sensitivity(
    asset_returns, "hierarchical_risk_parity", max_workers=2
)
```

## 保存データの検証

画面から出力したZIPは、通信なしで整合性の確認とバックテストの再計算ができます。

```bash
# チェックサム・ファイル構成を検証
python -m src.export_verify quantalloc_v022_analysis.zip --integrity-only

# 保存データで分析を再計算
python -m src.export_verify quantalloc_v022_analysis.zip
```

## 注意事項

株価はYahoo Financeから取得します。分析結果は過去データに基づくもので、将来の運用成績を保証しません。TOPIX側の売買コストは控除していません。ブラック・リッターマンのサンプル見通しは説明用の仮定です。ZIPのハッシュ検証はデータの真正性を証明するものではありません。
