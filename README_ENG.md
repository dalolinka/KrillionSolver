# KrillionSolver

**English** · [Polski](README_PL.md)

KrillionSolver is a Windows 11 desktop assistant for Krillion. It reads the question from a visible Roblox window, searches for answers locally, and can request more suggestions from Groq. You choose which answer to copy and record the score the game awards.

The engine distinguishes new AI suggestions from saved ones, checks how obvious an answer is for the current question, and compares it with results from past rounds. Hover over the answer source to see why it ranked where it did. The answer quality report (in Polish) covers the 120B and 20B model comparison, the 31-question evaluation, and the limits of the ranking system. [Answer quality report](RANKING_REPORT.md)

## Getting started

On Windows 11 with Git and Python 3.13 installed, open PowerShell. For a fresh checkout, run the following commands. If you already have the repository, open its directory.

```powershell
git clone https://github.com/dalolinka/KrillionSolver.git
cd KrillionSolver
```

Create a virtual environment and install the dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

You can activate the environment with `.\.venv\Scripts\Activate.ps1`. On macOS and Linux, the equivalent command for a Python environment is `source .venv/bin/activate`. The desktop app itself requires Windows because it captures the game window through Win32.

To search the full answer archive, run the importer once after cloning. It downloads the public archive and builds a local `krillion.db`. You can also pass the path to a downloaded `.jsonl.gz` file. If you skip this step, the assistant starts with the examples in `answers.json`.

```powershell
.\.venv\Scripts\python.exe .\import_dataset.py
```

To enable Groq, create a file named `.env` in the project directory and replace the example value with your API key.

```dotenv
GROQ_API_KEY=your_groq_api_key
```

The ranking learns from recorded scores and favors answers that earned 85–100 points. To change how risky the suggestions are or adjust their style, edit the instructions in `answer_strategy.py`. To adapt detection to another game, use `game_window.py` for window selection and `vision.py` for panel recognition.

Start the assistant from the project directory.

```powershell
.\.venv\Scripts\python.exe .\main.py
```

1. Place the assistant beside the visible game panel. Click **Automatic Detection OFF** to switch detection **ON**, then return to the game.
2. When the assistant recognizes a question, it shows the top answer, its source, alternatives, and the time each stage took. **Copy best** copies the top answer. Clicking an alternative copies it and fills in the answer field for recording the result.
3. **Generate Rarer Answers** adds suggestions to the current list. **Automatic AI fallback** requests more answers when there are few strong local examples or saved AI suggestions. Turn it off to work locally.
4. After the round, check the question and answer under **Register game result**, select the score, and click **Save result**. Each click records one play. A score of 0 excludes that answer from future suggestions for the same question.
5. For a different game layout, click **Manual Scan**, drag over just the question text, and release the mouse. Press Esc to cancel. A selection inside the game window also saves the region’s relative coordinates for later scans. You can also type a question and press Enter.

Automatic scanning starts when the Roblox window is visible. The detector was built for Krillion’s unlimited mode in Roblox. It pauses when you minimize the game or switch to an application other than the assistant. Covering the question panel can also pause recognition. The `solver.log` file records timings for capture, detection, OCR, local search, and Groq requests.

## Audit of the first rebuild

### Search and ranking

At the time of the audit, the `answers` table held 1,723,073 rows covering 1,018 distinct questions, with 98 records marked as verified. Each question–answer pair has a unique key. The previous solver fetched every matching row, normalized questions repeatedly, and sorted results on the UI thread. “Name a news organization” returned 98,965 entries. The old normalization already matched the capital-city example. For “Something found at a birthday party,” the similarity score was 82.7%, below the 92% threshold, so the solver missed an existing entry.

The rebuilt solver uses a question catalog, exact and normalized matching, RapidFuzz, and local MiniLM embeddings. The ONNX weights and vocabulary are in `models/all-MiniLM-L6-v2`. The audited SQLite index held 1,018 vectors. The solver computes additional vectors as questions are added. It compares question wording and constraints to distinguish national capitals from state capitals, keep regions and numeric ranges separate, and honor conflicting letter requirements. For selected categories, it can reuse an answer from a narrower category for a broader question. Ambiguous paraphrases may need AI assistance or a text correction.

| Source in the app | Meaning |
| --- | --- |
| Roblox | The most recent recorded score for this question and answer. After multiple plays, the app also shows the number of attempts and the average score. |
| Archive | An imported answer for this question, with a score if one was available. |
| Related | An answer from a differently worded question or a compatible subcategory. The label identifies the original question. |
| AI | A model suggestion saved in SQLite and available after restarting. |

Each play adds a row to the `observations` table. Ranking uses the average of actual scores, favors proven answers worth 85–100 points, and lowers the rank of poor performers. The original app overwrote the previous score for each pair. The migration recovered the 98 observations still present at the time. Earlier scores had already been overwritten. Recording new rounds continues to update the database.

### Detection and threading

Three screenshots were used for calibration. Win32 locates the visible Roblox player window, and MSS captures its client area. OpenCV searches at several scales for the “PROMPT” header, the caption below the question, and features specific to the menu and results screens. For unfamiliar layouts, the detector also uses rectangles, text clusters, and manual calibration. It waits for two matching frames to stabilize the reading. An image fingerprint limits RapidOCR calls to changed regions. Words are ordered by screen position, fixing a case where “a” moved to the end of the sentence.

OCR, search, and Groq requests run outside the UI thread. AI requests run one at a time. The app checks the question ID before displaying a response, so a late reply is discarded if you edit the question or start another round. The AI receives a limited set of matching examples and a list of exclusions. The app checks the response format and any supported letter or length constraints. The game ultimately determines which suggestions it accepts and how many points they earn.

After an HTTP 413 response, the app retries once with a smaller context and a lower generation limit. After a 429, it honors `Retry-After` and shows the time until the next attempt for longer waits. [Groq error documentation](https://console.groq.com/docs/errors)

### Measurements on the audit machine

| Test | Result |
| --- | --- |
| Previous version, local search | Capital-city question, 536 ms. Birthday-party question, 467 ms with no match. News-organization question, 785 ms before the list appeared. |
| Rebuilt version, 15 runs per question | Median of 22 ms for the capital, 4 ms for the party, 39 ms for the news organization, and 4 ms for a paraphrased farm-animal question. |
| Vector index | Computing the vectors for the first time took 4.29 s. Starting search with the existing index took about 0.25 s. |
| OCR on the same reference image | The previous version took 4.29 s and 2.89 s and returned words out of order. The rebuilt version took 623 ms on the first read and 116–134 ms after warm-up, with the correct word order. |
| Live private Roblox session | The assistant recognized “Name a video game console.” in 268 ms. Search took 5.4 ms and returned 29 entries. The top answer was “Epoch Game Pocket Computer,” worth 100 points in the archive. |
| Live Groq request and persistent cache | Groq returned eight titles for “Name a horror movie.” in 781 ms. Reading the results back from SQLite took 1.2 ms. |

The OCR timings exclude the wait for a stable frame. The Groq latency comes from one successful request. Measuring the models’ in-game scores requires observations from additional rounds.

### Verification and data backup

The first audit used 14 tests covering real screenshots at three scales, two-line questions, a private frame replay, a change to part of a question, deduplication, HTTP 413 and 429 handling, ranking, migration, and saving results through the UI. Replaying the menu, question, and results sequence triggered one OCR read. The tests write their results to separate databases.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

During the audit, a local backup of the pre-upgrade version was saved in `backups/pre-upgrade-20261124-225514`. It included a consistent SQLite snapshot, the earlier Python modules, and both JSON files. SQLite’s integrity check returned `ok` for both databases. The SHA-256 digest of all original `answers` rows, read in ID order, matched before and after the migration. Groq configuration remained in the local `.env` file in the project directory.
