# mic-studio

> 安いヘッドセットのマイクを、スタジオ機材に近い音にするリアルタイム音声処理。AI ノイズ除去・EQ・ディエッサー・コンプレッサーを 10 ms ごとに通し、仮想オーディオケーブル経由で Discord・Zoom・OBS に送ります。

[English](README.md)

![信号の流れ: マイク、EQ、DPDFNet-2、ディエッサー、コンプレッサー、ゲインとリミッター、仮想ケーブル、通話アプリ](docs/chain.svg)

## 何をするものか、なぜ作ったか

ゲーミングヘッドセットのマイクは、400〜630 Hz のこもり、10 kHz より上が出ないこと、ファンや部屋の雑音、
口との距離で変わる音量、といった弱点があります。`mic-studio` はそのマイクの音を小さな処理の列に
通し、結果を仮想オーディオケーブルへ流します。通話や録画のアプリは、そのケーブルをマイクとして選ぶだけで使えます。

- **ゲームと同時に動かせる軽さ。** CPU は 1 コアの 33%（22 スレッドのノート PC 全体では 1.5%）、GPU は使わず、メモリは 201 MB です。
- **処理のコードは 1 本。** ライブ処理とオフラインの書き出しが同じ Python のコードを使うので、録音を書き出した結果は、ライブで流したときの音と一致します。
- **まず測定、次に耳で選ぶ。** 候補は NISQA と DNSMOS で、同じ区間どうしの差とブートストラップ区間で比べ、指標で決まらないものは目隠しの聞き比べで決めました。うまくいかなかった案も書いてあります（[docs/DESIGN.md](docs/DESIGN.md)、英語）。
- **チェーンは JSON ファイル。** 段の入れ替え、ノイズ除去モデルの差し替え、EQ の自作が、コードを触らずにできます。

## 結果

1人の声・1台のヘッドセット（Razer Barracuda X Chroma）での測定です。実験では作者の声に合わせた EQ のチェーン（`game`・`chat_vt100`・`chat_thick`・`game_rich`）を使いましたが、これらは個人向けなので同梱していません。同梱するのは中立の `starter` 1本だけで、自分の EQ はその上に作ります。品質の行は、同じ 26 区間（各 8 秒）の
NISQA MOS の対の差で、基準は各行に書いたもの、区間は 95% ブートストラップです。

| 比較 | NISQA MOS の差 |
|---|---|
| `game` チェーン（DPDFNet-2）と生のマイク | **+0.466** [+0.36, +0.59]（4.299 から 4.765） |
| オフラインの ClearVoice（ノイズ除去＋帯域拡張）と生のマイク | -0.50 [-0.67, -0.33] |
| `chat_thick` と `chat_vt100` | +0.073 [+0.046, +0.104] |
| `game_rich` と `chat_thick` | -0.11 [-0.14, -0.09] |
| NVIDIA Studio Voice（Default）と `chat_thick` | +0.05 [-0.01, +0.12]（差なし） |

| 負荷・確認 | 値 |
|---|---|
| DNSMOS P.835 OVRL（生 と `game`） | 3.32 と 3.34（下がっていない） |
| 声と声の合間の差（生 と `game`） | 38 dB と 51 dB |
| 無音の部屋を処理した後 | -124 dBFS |
| 10 ms ブロックあたりの処理時間 | 中央値 2.8 ms、p99 5〜6 ms |
| CPU・メモリ | 1 コアの 33%（全体の 1.5%）・201 MB |
| 遅延（マイクのコールバックから出力まで。PortAudio の時刻から計算） | 溜め 2 ブロック: 中央値 30〜35 ms、p95 34〜37 ms。既定の 3 ブロック（ゲームと通話アプリが動く状態）: p50 31.4 ms、p95 41.5 ms。どちらも**下限の目安**で、音での実測はしていません（実際は 30〜85 ms 程度と見ています） |

負荷の行は、元のライブ実測の値です。このリポジトリの形では測り直していません。

![NISQA の対の差と 95% 区間](docs/ab-results.png)

これは 1 人の声での測定で、録音は公開していません。表の全体、測り方、止める規則、効かなかった案は
[docs/DESIGN.md](docs/DESIGN.md)（英語）にあります。

## クイックスタート（Windows 10/11）

Python 3.11 以上と、仮想オーディオケーブル（例: [VB-CABLE](https://vb-audio.com/Cable/)。寄付ウェア。このリポジトリには含みません）が要ります。

```powershell
git clone https://github.com/shoronpou/mic-studio.git
cd mic-studio
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m micstudio models download      # DPDFNet-2 の重み（Apache-2.0）を ./data/models に取得
python -m micstudio devices              # マイクと「CABLE Input」の名前を確認
python -m micstudio live --input "Razer Barracuda X" --output "CABLE Input" --chain starter
```

そのあと、Discord・Zoom・OBS のマイクに **CABLE Output** を選びます。アプリ側のノイズ抑制・エコー除去・自動ゲインは
切ってください。止めるときは Ctrl+C です。止めるとケーブルが無音になるので、アプリのマイクをヘッドセットに戻してください。

`--input`・`--output` には、デバイス番号か名前の一部（大文字小文字は区別しません。WASAPI を優先します）を渡せます。
Razer のヘッドセットは、動作を確かめた一例です。

音声デバイスに触れずに試すには:

```powershell
python -m micstudio render noisy.wav clean.wav --chain starter
python -m micstudio calibrate noisy.wav --chain starter     # -20 LUFS に合わせる出力ゲインの目安を出す
python -m pytest                                            # 合成信号だけのテスト
```

最初の起動ではモデルの初期化に約 1 秒かかり、短い途切れが 1 回出ることがあります。

## しくみ

```text
マイク（WASAPI 共有・48 kHz・10 ms）→ EQ → DPDFNet-2（ONNX・CPU）→ ディエッサー → コンプレッサー
    → ゲイン → リミッター → 3 ブロックの溜め → 出力デバイス（仮想ケーブル）
```

- `micstudio/dsp.py`: 各段（RBJ バイクアッドの EQ、帯域分割ディエッサー、ソフトニーのコンプ、先読みなしのリミッター、エキスパンダー、サチュレーター、パラレルコンプ、エキサイター）。すべて因果的で、ブロックをまたいで状態を持ちます。
- `micstudio/models.py`: ストリーミング版 DPDFNet-2 の包み。勝手にダウンロードせず、重みが無いときは取得方法を書いたエラーを出します。
- `micstudio/live.py`: PortAudio に依存しない溜めとクロックずれの処理 `Bridge`（単体テストあり）と、2 つのデバイスを開く `run_live`。
- `micstudio/render.py`: オフラインの書き出しと音量の目安の計算。
- `tools/`: NISQA の採点と対の比較、目隠し聞き比べのページ作成、Opus の往復、音で測る遅延の測定。

## 設定

| 設定 | 方法 |
|---|---|
| データの置き場（モデル・自分のチェーン・結果） | `MIC_STUDIO_DATA` か `--data`。既定は `./data`（git の対象外） |
| チェーン | `--chain <名前か .json のパス>`。名前は `<data>/chains/`、次に `./chains/` の順に探します。`raw` は素通し |
| 出力の溜め | `--target-q 3`（10 ms のブロック数）。小さいほど遅延が減り、途切れやすくなります |
| 実行中の反映 | チェーンのファイルが変わると読み直します。`--no-watch` で止められます |
| 統計 | `--status-file stats.json` で、音切れ・捨てたブロック・処理時間・遅延を 1 秒ごとに書きます |
| NISQA の場所 | `NISQA_DIR`（既定は `<data>/models/NISQA`） |

チェーンは段の並びです。

```json
{"stages": [
  {"type": "eq", "filters": [["HP", 80, 0, 0.707], ["PK", 200, 3.0, 0.9]]},
  {"type": "model", "name": "dpdf"},
  {"type": "deess", "lo": 4000, "hi": 9500, "thresh_db": -36, "ratio": 3.0},
  {"type": "comp", "thresh_db": -32, "ratio": 3.0, "attack_ms": 8, "release_ms": 120},
  {"type": "gain", "db": 12.0},
  {"type": "lim", "ceiling_db": -2.5, "release_ms": 60}
]}
```

EQ のフィルターは `[種類, 周波数 Hz, ゲイン dB, Q]` で、種類は `HP`・`LP`・`PK`・`LSC`・`HSC` です。式は RBJ クックブックで、
Equalizer APO のフィルターと同じです。同梱するチェーンは `starter` 1本だけです（ハイパス・DPDFNet-2・ディエッサー・
コンプレッサー・ゲイン・リミッター。マイク固有の EQ なし）。`./data/chains/` に写し、自分の声の録音で `calibrate` を実行して、
EQ の段を足してください。作り方は [docs/DESIGN.md](docs/DESIGN.md) にあります。

## 限界

- 測ったのは 1 人の声と 1 台のヘッドセットだけです。EQ を作った録音の一部（4 本中 2 本）を採点にも使っています。
- NISQA は予測値です。最終の選択は聞き手 1 人の耳で決めています。
- 遅延は下限の目安で、音での実測はしていません。ゲームの FPS への影響、再起動後の動作、長時間の安定性は、このリポジトリでは確かめていません。
- 見張り役はありません。処理が止まると出力は無音になります（作者の環境では、別のソフトと組み合わせた見張り役が生のマイクに戻していましたが、このリポジトリには含みません）。
- ライブ処理が使えるのは Windows だけです。オフラインの書き出しとテストは Windows でなくても動きます。
- ヘッドセットのマイクが拾っていない 10 kHz より上の「空気感」は、ソフトでは足せません。作って足すと品質の点が下がりました。
- ライブ処理（`micstudio live`）は、このリポジトリの形では実機の音声デバイスで動かしていません。溜めの処理の単体テストと、同じチェーンのオフライン実行で確かめています。

## 第三者のモデルとライセンス

このリポジトリにはモデルの重みも録音も入っていません（`*.onnx`・`*.tar`・`*.wav`・`data/` は git の対象外）。
ライセンスは公式のリポジトリで確認しました。

| 部品 | 用途 | ライセンス | 備考 |
|---|---|---|---|
| [DPDFNet](https://github.com/ceva-ip/DPDFNet)（Ceva IP）と [Hugging Face](https://huggingface.co/Ceva-IP/DPDFNet) の ONNX 重み | ライブのノイズ除去 | Apache-2.0（コードと、Hugging Face のモデルカード） | `models download` で取得。`dpdfnet2_48khz_hr` |
| [NISQA](https://github.com/gabrielmittag/NISQA) のコード | 評価だけ | MIT | 必要なときだけ取得 |
| NISQA の重み（`nisqa.tar`） | 評価だけ | **CC BY-NC-SA 4.0（非商用・継承）** | チェーンの実行には不要。`models download nisqa` には `--accept-nisqa-license` が必要。商用の製品にこの採点を使わないでください |
| [DNSMOS P.835](https://github.com/microsoft/DNS-Challenge) | 上の数値の確認用の指標 | リポジトリ全体の表示: コードは MIT、内容は CC BY 4.0。ONNX の重みだけの個別のライセンス表示はなし | **同梱せず、実行にも不要。** 重みの条件はリポジトリの表示からの推定で、ファイルごとの明記ではありません |
| ClearVoice（ClearerVoice-Studio） | 設計メモの中の、オフラインでの比較 1 件 | このコードは使っていません | 引用のみ |
| Python パッケージ | numpy・scipy・sounddevice・soundfile・pyloudnorm・pandas・onnxruntime・librosa | BSD / MIT / ISC | PyPI から導入 |
| [VB-CABLE](https://vb-audio.com/Cable/) | 仮想ケーブル | VB-Audio の寄付ウェア | 自分で導入。再配布はしません |

## ライセンス

[MIT](LICENSE)、Copyright (c) 2026 shoronpou。第三者の部品は、上の表のそれぞれのライセンスに従います。
