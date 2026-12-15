# Benchson - מסמך המשך לסשן הבא, 2026-12-15

תוויות: [V] אומת, [R] דווח ולא אומת מחדש, [D] החלטת תכנון, [U] לא ידוע. פרטי רקע מלאים: `claude/workday_summary_2026-12-15.md`.
אין לפתוח מחדש את ניסויי R2/aLoRA (הושלמו). אין לשנות הקצאות קפואות, שערי איכות או ארכיטקטורה.

## 1. מצב נוכחי
- תשתית היצירה המורחבת מומשה ונבדקה (**729 בדיקות מקומיות, OK** על הקוד הסופי [V]) ופרוסה ב-BGU (34/34 sha256 [R]).
- ממתינים לאישור מנהל האשכול לאחסון כ-108GB (128GB עם מרווח). עד אז: אין הורדות, אין smoke, אין ייצור.
- Git: העבודה של היום נעשתה commit מקומי אחד על `improve-data-generation` (ההאש ב-`git log -1`). ה-push ידני על ידי בר.
- **Clone נקי של Git אינו מספיק להרצת התהליך המלא:** נדרשים הארטיפקטים הקפואים שנשמרו בנפרד (סעיף 15).

## 2. נתיבים
- Mac (ריפו): `/Users/bar/PycharmProjects/benchson`.
- BGU: SSH `elhayanb@slurm.bgu.ac.il`; פריסה `~/ibm-benchson/extv2_root` (עותק git מבודד, sparse, מ-bundle של `b652e17`); `~/ibm-benchson/r1_root` נשמר ללא שינוי (לא ריפו); נתוני release היסטוריים `~/ibm-benchson/r1_sources/release_7k/`; חבילת הפריסה `~/extv2_deploy/`; מטמון מודלים מתוכנן `~/ibm-benchson/extv2_models` (טרם נוצר/אושר).
- תוצרים: מניפסטים קפואים `outputs/extended_test_v2/frozen/`; ניתוח הקשר `outputs/extended_test_v2/analysis/context_requirements.json`; ספריית ריצה קבועה `outputs/extended_test_v2/run1` (ב-`extv2_root`); גיבוי ארוז `outputs/extended_test_v2/backup/` (סעיף 15).

## 3. סביבות Python
- BGU generation/validation: `BPY=$HOME/.conda/envs/benchson/bin/python` (3.13.18; openai, jsonschema, deepdiff קיימים [R]).
- BGU vLLM משותפת: `VPY=/storage/cluster/vLLM2/bin/python` (vLLM 0.30.0, PyTorch 2.13.0+cu130 [R]). אין לשנות אותה.
- `/storage/cluster/llm` אינו נגיש; אין לעקוף את ההרשאות.
- Mac: Python 3.10; בדיקות מקומיות דורשות `PYTHONPATH=$HOME/pylibs` בסשן הזה (pyarrow).

## 4. מודלים (revisions נעוצים; אין להחליף אוטומטית ב"אחרונים")
- generator: `openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (בלי `original/*` ו-`metal/*`, כ-65GB).
- validator: `Qwen/Qwen3.5-35B-A3B-FP8@9d1823d2dee688a6b25e77009dc727688c44936e` (כ-43GB).
- ה-revisions נלקחו מעותקים שמורים [R]: `bgu_models.py latest` משווה בלבד; עדכון רק בהחלטת בר, דרך `GEN_REVISION` / `VAL_REVISION`.

## 5. תצורה מאושרת (`configs/test_extension_v2_bgu_vllm.json`)
- generator: חלון 65,536, `max_tokens` 8,192, temp 0.7, top_p 0.95, concurrency 4; validator: חלון 49,152, `max_tokens` 4,096, temp 0.0, `enable_thinking=false`.
- שערי איכות ללא שינוי (round-trip 0.9, grounding 0.9, `max_build_attempts` 3, naturalize 2); הקצאות קפואות; 2,100 = 436 מקוריות + 1,664 חדשות.
- סטייה מתודולוגית מתועדת: ולידטור 35B-A3B במקום 397B (אין טענת שקילות).
- Slurm: `--gpus=rtx_pro_6000:2`, 8 CPU, `--mem=40G` (נמדד, לא הנחה), `--tmp=30G`, `--time=06:00:00` (המלצה), `--requeue`, `--signal=B:TERM@600`. util: generator 0.85, validator 0.60, `--max-num-seqs 16`.

## 6. פקודות להמשך (BGU; הכול מתוך `~/ibm-benchson/extv2_root`)
משתנים משותפים:
```bash
cd ~/ibm-benchson/extv2_root && mkdir -p logs
export MODEL_CACHE_DIR=$HOME/ibm-benchson/extv2_models
BPY=$HOME/.conda/envs/benchson/bin/python; VPY=/storage/cluster/vLLM2/bin/python
```
**א. אחסון (רק אחרי אישור מנהל; בדיקה טכנית בטוחה, מוחקת רק קובץ הבדיקה):**
```bash
bash -euo pipefail <<'EOF'
D=$HOME/ibm-benchson/extv2_models; mkdir -m 700 -p "$D"
df -hT "$D"; df -i "$D" | tail -1; quota -s 2>&1 | head -3 || true
P="$D/.space_probe_do_not_keep"; trap 'rm -f -- "$P"' EXIT
for g in 16 32 48 64 80 96 112 130; do fallocate -l ${g}G "$P" && echo "allocated ${g} GiB OK" || { echo "FAILED at ${g} GiB"; exit 1; }; done
echo "PROBE PASSED"
EOF
```
**ב. מטמון קיים והשוואת revisions (מידע בלבד):**
```bash
$VPY src/bgu_models.py check --cache-dir "$MODEL_CACHE_DIR" --also ~/.cache/huggingface/hub
$VPY src/bgu_models.py latest
```
**ג. הורדה:**
```bash
$VPY src/bgu_models.py download --cache-dir "$MODEL_CACHE_DIR" --role all --dry-run
nohup $VPY src/bgu_models.py download --cache-dir "$MODEL_CACHE_DIR" --role all > logs/extv2_model_download.log 2>&1 &
```
**ד. שלמות המודלים (קוד יציאה; כל תוצאה אחרת מ-VERIFY OK אומרת לעצור):**
```bash
for r in generator validator; do $VPY src/bgu_models.py resolve --cache-dir "$MODEL_CACHE_DIR" --role $r || { echo "RESOLVE FAILED: $r"; false; }; done
$VPY src/bgu_models.py verify --cache-dir "$MODEL_CACHE_DIR" --role all && echo "VERIFY OK" || echo "VERIFY FAILED"
```
**ה. Preflight CPU בלבד:**
```bash
bash slurm/extension_v2_dual_vllm_smoke.sbatch --preflight cluster && echo "SMOKE PREFLIGHT PASSED" || echo "SMOKE PREFLIGHT FAILED"
bash slurm/extension_v2_dual_vllm.sbatch --preflight cluster && echo "GENERATION PREFLIGHT PASSED" || echo "GENERATION PREFLIGHT FAILED"
sbatch --test-only --mem=40G slurm/extension_v2_dual_vllm_smoke.sbatch
```
**ו. Smoke GPU והמדידה:**
```bash
sbatch --mem=40G slurm/extension_v2_dual_vllm_smoke.sbatch        # רושמים JOB
sacct -j $JOB --format=JobID,State,Elapsed,ReqMem,MaxRSS,AllocCPUS,TotalCPU,ExitCode
grep -E "cgroup memory\.(peak|max|events)" logs/extv2-smoke-$JOB.out | tail -6
sort -k2 -n logs/extv2-${JOB}-r0-memory.log | tail -1
python3 -m json.tool logs/extv2-smoke-${JOB}-r0.json | head -80
```
מה לבדוק ב-smoke: ששני השרתים נטענו (תאימות SM120), `models`/`tokenize`/`json`/`no_leak`/`round_trip`/`long_fit`/`runner` PASS, אין סמני harmony או think ב-`content`, ספירת הטוקנים המדויקת של הפרומפט הארוך ביותר, ושימוש בזיכרון GPU ו-RAM. כישלון אינו מעיד על באג במסגרת; להחליט על `GEN_VLLM_EXTRA_ARGS` או `VAL_VLLM_EXTRA_ARGS` רק מתוך לוג השרת.
**ז. ייצור מלא (רק אחרי smoke תקין; `--mem` לפי המדידה, בערך peak + 25%):**
```bash
sbatch --time=06:00:00 --mem=40G slurm/extension_v2_dual_vllm.sbatch
```
יציאה 0 = הושלם; יציאה 2 = להגיש job נוסף (אותה ספרייה, resume מה-ledger); להגיש ידנית, לא בשרשרת dependency. כל attempt כותב לוגים לפי `<job>-r<attempt>`. מועמדים שהופסקו אינם מנוסים שוב אלא עם `RETRY_INTERRUPTED=1`. אסור לערוך את קובץ ה-config בין jobs (הריצה תסרב להמשיך).
**ח. הרכבה ואימות הסט הסופי (CPU בלבד):**
```bash
$BPY -B src/freeze_test_extension.py assemble --run-dir outputs/extended_test_v2/run1 --out-dir outputs/extended_test_v2/dataset
$BPY -B src/freeze_test_extension.py validate --dataset-dir outputs/extended_test_v2/dataset --source-root $HOME/ibm-benchson/r1_sources
```
(`--source-root` חייב להכיל `prepare_original_3k.jsonl`, `prepare_release_7k.jsonl` ו-`release_7k/`; לאמת קודם עם `r1_plan.source_hash_problems`, צפוי `[]`. אם `r1_root` הוא ה-root הנכון, להשתמש בו.) [U: לא אומת איזו תיקייה מתאימה]

## 7. אחרי הייצור: ניתוח אורך וקושי
- שימוש חוזר: `src/data_generation/complexity.py`, `controlled_experiment/scripts/analyze_r1_errors.py`, `analyze_r2_errors.py`, `analyze_tokens.py`. הרחבה נדרשת: טוקנים של הפרומפט המלא, עומק סכמה, מספר properties/required, מילות composition (anyOf/oneOf/allOf), סוג תיקון ב-fix וסוג פעולה ב-modify.
- קבוצות אורך לפי רבעונים; לא מגדירים קושי לפי ביצועי R0/R1; ניתוח תא אורך x קושי תיאורי בלבד.

## 8. הערכת R0/R1 על הסט החדש (בלי אימון מחדש)
- דורש הכללת `controlled_experiment/scripts/eval_r0_plan.py` (קבועים `ROWS_PER_FAMILY`/`TEST_ROWS` של 450, sha מוצמד ב-`r1_plan.TEST_SHA256`), `build_eval_publication.py` ו-`lm_eval_tasks/utils.py` (סינון tier) לפרמטר מספר שורות ו-sha לכל קובץ מבחן. אין לשנות תוצאות היסטוריות של 450 השורות.
- מדדים מראש: Hard-9 לא ממושקל (ראשי), כל 21 לא ממושקל (משני), 436 מקוריות נקיות (זוגי היסטורי). לדווח את הסטייה הוולידטורית.
- תחזיות R0/R1 הקיימות על 450 נשארות כפי שהן.

## 9. הערכה חיצונית על JSONSchemaBench
- להשתמש ב-`external_jsb_pool.json` (מופרד מהמבחן המורחב; נבדק disjointness; **מחוץ ל-Git**, ראו סעיף 15). ב-Github_hard וב-Kubernetes ה-JSB test הנקי קטן (12 ו-2), לכן ההערכה שם על JSB train/val מסונן ואינה ניתנת להשוואה לציוני JSB רשמיים.
- [U] אין בריפו סקריפטי הערכת JSB ואין אימות של תמיכת lm-eval ב-JSB; נדרשת בנייה נפרדת. ניסוי A2 הקודם על JSB הרשמי אינו נקי (חפיפה).

## 10. חסמים וסיכונים פתוחים
- אישור אחסון, מכסה אישית, SM120, parser של reasoning, revisions שלא אומתו, באג `_inject_error_info` (מועמד אחד), הסטייה הוולידטורית: ראו סעיף 15 במסמך הסיכום.
- כל כשל במהלך smoke: לאסוף את `logs/extv2-<job>-r0-*.log` ואת דוח ה-JSON לפני כל שינוי.

## 11. אילוצים קבועים
- לא `git add .`; בלי `.idea`, מפתחות, `.env`, משקלים, קבצים זמניים, `r1_results`, `r2_results`, `publication_staging`, `discordant_cases.jsonl`, tokenizer או predictions גולמיים.
- Commit identity: Bar-Elhayani <barelhayani7@gmail.com>; בלי קישורי סשן פרטיים בהודעת commit. push ו-upload ל-HF ידניים על ידי בר; יעד מחקר יחיד: דאטהסט פרטי `benchson-research/benchson-data-experiments`.
- בלי שינוי בהקצאות הקפואות ובשערי האיכות; הערות קוד באנגלית בלבד.

## 12. סטטוס Git
- commit מקומי אחד (33 קבצים: 31 מאושרים ועוד שני מסמכי `claude/`). אין push; בר מבצע אותו ידנית: `git push origin improve-data-generation`.
- ה-clone ב-BGU נשאר על `b652e17` ומאומת ב-sha256; commit חדש אינו דורש סנכרון מחדש.

## 13. בדיקות
- מקומי (סוף היום): **729 בדיקות, OK** על הקוד הסופי. BGU: `tests.test_extension_bgu` (38) OK [R]. להריץ שוב את כל הסוויטה אחרי כל שינוי קוד לפני commit.

## 14. מה נכנס ל-commit
- תיעוד, Slurm ובדיקות: `docs/test_extension.md`; `slurm/extension_v2_dual_vllm.sbatch`, `slurm/extension_v2_dual_vllm_smoke.sbatch`, `slurm/lib_extension_v2_dual.sh`; `tests/test_extension_bgu.py`, `tests/test_extension_readiness.py`, `tests/test_test_extension.py`; `claude/workday_summary_2026-12-15.md`, `claude/next_session_handoff_2026-12-15.md`.
- קוד (16): `src/analyze_extension_context.py`, `src/analyze_schema_length.py`, `src/bgu_models.py`, `src/build_extension_manifests.py`, `src/check_watsonx_models.py`, `src/freeze_test_extension.py`, `src/run_test_extension.py`, `src/smoke_extension_servers.py`, `src/data_generation/extension_{check,context,plan,pool,run}.py`, `src/llm/openai/openai_usage_provider.py`, `src/llm/token_estimate.py`, `src/llm/watsonx/watsonx_chat_provider.py`.
- תצורות (נוספו עם `git add -f`, placeholders מסוג `${ENV}` בלבד): `configs/test_extension_v2.json` (היסטורי, watsonx), `configs/test_extension_v2_bgu_vllm.json`, `configs/test_extension_v2_openai_compatible.json`.
- מניפסטים קטנים (`git add -f`): `outputs/extended_test_v2/frozen/{FROZEN_SHA256SUMS.txt,generation_candidates.json,retained_originals.json,pool_build_report.json}` ו-`outputs/extended_test_v2/analysis/context_requirements.json`.

## 15. ארטיפקטים מחוץ ל-Git: מיקומים ושחזור
**אין להניח שכל התהליך משוחזר מ-clone נקי.** מחוץ ל-Git (ונדרשים): `generation_candidate_schemas.jsonl` (8.3MB, גופי סכמות), `external_jsb_pool.json` (2.4MB), `release/scale-only-7k/*/{train,test}.jsonl` (כ-43MB), `data_published/7962b0947f7d/reserved_schemas.json`, וכן `outputs/jsb_full_5bd0f46/` (JSONSchemaBench revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`, 17MB). סכומי הביקורת מזהים שינוי בלבד ואינם משחזרים קובץ חסר.
- מיקומים: Mac `/Users/bar/PycharmProjects/benchson/outputs/extended_test_v2/frozen/`; BGU `~/ibm-benchson/extv2_root/outputs/extended_test_v2/frozen/` (הועתק ונבדק [R]); גיבוי ארוז ב-Mac: `outputs/extended_test_v2/backup/extv2_frozen_artifacts_2026-12-15.tar.gz` (כ-21MB, sha256 `246aee54212f4cc478ab23d67d3d3a5ba545d0499da689e53855102ac8fee6c6`, קובץ `.sha256` לצידו; שחזור ניסיוני לתיקייה זמנית עבר את בדיקת ה-frozen [V]).
- **פעולה ידנית שנותרה לבר:** להעתיק את הגיבוי הארוז ואת ה-`.sha256` למיקום פרטי מחוץ למחשב (המאגר הפרטי `benchson-research/benchson-data-experiments` או אחסון מוסדי). לא בוצעה העלאה כלשהי.
- שחזור מגיבוי:
```bash
cd <repo root>
shasum -a 256 -c <backup>/extv2_frozen_artifacts_2026-12-15.tar.gz.sha256        # sha256sum -c ב-Linux
tar -xkzf <backup>/extv2_frozen_artifacts_2026-12-15.tar.gz                       # -k: אינו דורס קבצים קיימים
(cd outputs/extended_test_v2/frozen && shasum -a 256 -c FROZEN_SHA256SUMS.txt)    # חמישה OK
```
- אם אין גיבוי: להעתיק מ-BGU; ואם אין גם זה, בנייה מחדש מ-`build_extension_manifests.py --jsb-dir outputs/jsb_full_5bd0f46 --source-root <R1 inputs dir>`, שחייבת להפיק בדיוק את סכומי `FROZEN_SHA256SUMS.txt` (אחרת אין להריץ יצירה). [U] הפרמטרים המדויקים של הבנייה הסופית אינם בשורת פקודה ב-Git; בנייה מחדש מ-clone נקי לא נבדקה.
