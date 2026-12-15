# Benchson - סיכום יום עבודה, 2026-12-15

תוויות: [V] אומת (קוד, חישוב, בדיקה או פלט שנצפה). [R] דווח על ידי בר או נקרא ממסמך ולא אומת מחדש. [D] החלטת תכנון. [A] הנחה. [U] לא ידוע או פתוח.
מצב בסוף היום: כל תשתית יצירת סט המבחן המורחב מומשה ונבדקה מקומית ופרוסה ב-BGU. לא הורדו מודלים, לא הוקצה GPU, לא הורצו smoke או ייצור. ממתינים לאישור מנהל האשכול לגבי כ-108GB של משקלים.

## 1. דרישות המנחה והמגבלות ההיסטוריות
- [R] דרישות המנחה (סט מבחן גדול ומאוזן יותר, בדיקת כוח סטטיסטי, ניתוח לפי אורך וקושי, והערכה חיצונית על JSONSchemaBench) מתועדות בקובץ הסטטוס `controlled_experiment/BENCHSON_RESEARCH_STATUS_2026-12-03.md` בסעיף דרישות המנחה. הנוסח המקורי לא נבדק מחדש היום [U]. במהלך היום הן תורגמו ליעד של 100 דוגמאות לכל אחת מ-21 המשימות (3 משפחות x 7 tiers).
- [V] מגבלות היסטוריות: סט המבחן המקורי הוא 450 שורות (150 למשפחה), 196 סכמות ייחודיות; בין 3 ל-48 שורות למשימה, כך ש-EM ברמת משימה רועש (תאי tier x משפחה: SE כ-3 עד 7pp).
- [V] ניתוח כוח על 450: MDE כ-4.7pp על כל 21 משימות; ההפרש הנצפה R1 מול R0 (+2.67pp) אינו ניתן להכרעה. ב-2,100: MDE כ-2.3pp על כל 21, כ-3.1pp על Hard-9 לפי שורות.
- [V] R0 ו-R1 הוערכו על 450 דוגמאות זהות (doc, prompt ו-target זהים לפי hash).
- [V] הערכת JSONSchemaBench הרשמית אינה נקייה: JSB test חופף לסכמות Benchson (Github_hard 330 מתוך 368, Kubernetes 256 מתוך 320 ועוד), לכן ניסוי A2 הקודם אינו schema-disjoint.

## 2. חקירת הזיהום וממצאיה [V]
- שמונה תכנים (hash קנוני) של סכמות Kubernetes משותפים לסט המבחן ול-R0/R1 train/val: 14 שורות מבחן, 16 שורות train/val (11 train, 5 val), 33 זוגות.
- חפיפת reference, פרומפט ותשובה: 0 מתוך 33 זוגות. זו חפיפת סכמה בלבד.
- ביצועים על 14 השורות: R0 14/14, R1 13/14. השפעה על EM מוחלט כ-+0.7pp (R0) ו-+0.2pp (R1) [I]; ההפרש R1-R0 כמעט לא מושפע.
- רגישות: 14 שורות מבחן נוספות (Glaiveai2K, Kubernetes) תואמות רק מבנית ל-train/val; לא הוחרגו, מסומנות כקבוצת רגישות (`n_structure_only_flagged` ב-`retained_originals.json`).
- R1 לא יצר זיהום חדש (0 שורות חדשות עם תוכן סכמה משותף למבחן).

## 3. הרציונל ל-436 + 1,664 וההחלטות [D]
- 450 המקוריות נשארות כפי שהן להשוואה היסטורית ולא משתנות. 14 השורות המזוהמות הוחרגו מהסט המורחב, ונשארו 436 מקוריות נקיות (create 148, fix 146, modify 142).
- היעד: 2,100 דוגמאות, 700 לכל משפחה. נוספות 1,664 דוגמאות חדשות (create 552, fix 554, modify 558). הסיבה לשינוי מ-NO-GO (ביקורת ראשונית, על ארטיפקטים מקומיים בלבד) ל-GO: הורדת JSONSchemaBench (revision `5bd0f4640badc6f3f02df796421d21cb0ca0b141`) חשפה 4,454 סכמות נקיות ייחודיות ב-JSB train/val שלא נוצלו ב-Benchson.
- נימוק: המלאי המקומי הנקי (Github_hard 6, Kubernetes 12 עד 16, Snowplow 65) לא הספיק ל-100 למשימה; JSB train/val סיפק את החסר בלי להשתמש ב-JSB test.

## 4. עיצוב הסט הסופי
הקצאה לכל משפחה (700) [V מהמניפסט]:

| tier | יעד למשפחה | מקוריות נקיות c/f/m | חדשות c/f/m |
|---|---|---|---|
| Github_easy | 40 | 14/14/14 | 26/26/26 |
| Github_medium | 210 | 20/28/28 | 190/182/182 |
| Github_hard | 200 | 33/48/47 | 167/152/153 |
| Glaiveai2K | 40 | 13/15/15 | 27/25/25 |
| Kubernetes | 60 | 21/21/28 | 39/39/32 |
| Snowplow | 70 | 6/8/7 | 64/62/63 |
| schemas | 80 | 41/12/3 | 39/68/77 |

- Hard-9 (Github_medium, Github_hard, schemas) הוא 490 למשפחה, 1,470 מתוך 2,100 (70%).
- שלושה מדדים נקבעו מראש [D]: (א) Hard-9 לא ממושקל (ראשי), (ב) כל 21 לא ממושקל (משני), (ג) EM על 436 המקוריות הנקיות להשוואה זוגית היסטורית.
- כלל fallback מוגדר מראש [D]: shortfall ב-`schemas` עובר בתוך אותה משפחה ל-Github_hard ול-Github_medium (הסך נשאר 2,100, הסטייה מתועדת).

## 5. כיסוי סכמות ארוכות [V/D]
- הגבלת 10KB על סכמות חדשות נפתרה: סכמה "ארוכה" היא סכמה קומפקטית מעל 10,240 בתים; תקרת היצירה 25,600 בתים; גדולות יותר עוברות ל-pool החיצוני עם הדגל `over_cap`.
- יעד: 10% long לכל משפחה (70 מתוך 700) ב-tiers Github_hard (22), Kubernetes (32) ו-schemas (16). חדשות נדרשות לכל משפחה: Github_hard 19/19/19, Kubernetes 25/21/21, schemas 11/14/16.
- מנגנון: `ExtensionRun` ממלא משבצות long רק במועמדי long; משבצת long שלא מתמלאת משוחררת למשבצת short (אירוע ledger `long_release`, משוחזר ב-resume).
- [V] מועמדי הייצור: 1,765, מתוכם 221 long.

## 6. מניפסטים קפואים ו-provenance [V]
- `outputs/extended_test_v2/frozen/`: `FROZEN_SHA256SUMS.txt` (5 קבצים), `generation_candidates.json` (sha 388b8c01...), `generation_candidate_schemas.jsonl` (03b2e7bf...), `external_jsb_pool.json` (ff07fa66...), `retained_originals.json` (5df2457a...), `pool_build_report.json` (7ec42911...). הריצה מסרבת להתחיל אם ה-sha256 לא תואם.
- בנייה מחדש עם בדיקת זהות ריצה חוזרת; הגרסאות הקודמות הועברו (לא נמחקו) ל-`superseded_frozen_10kb_cap/` ול-`superseded_frozen_pre_target_field/`.
- מקור הסכמות: JSONSchemaBench revision `5bd0f46...`, הקורפוס הנוכחי של Benchson (`release/scale-only-7k`) וה-`data/schemas` המקומי.

## 7. הפרדת הערכה חיצונית על JSONSchemaBench [D/V]
- המבחן המורחב אינו משתמש ב-JSB test (חוץ מ-JSS מוגבל), כדי שהנקי ישמש להערכה חיצונית.
- `external_jsb_pool.json` מתעד את מלאי ההערכה החיצונית בנפרד, עם בדיקת disjointness מול כל סכמות Benchson ומול המבחן המורחב.
- פשרה [V]: ב-Github_hard וב-Kubernetes נשארו רק 12 ו-2 סכמות נקיות ב-JSB test הרשמי, ולכן ההערכה החיצונית שם חייבת להשתמש ב-JSB train/val מסונן, ואינה ניתנת להשוואה לציוני JSB מפורסמים.
- [U] לא קיימים בריפו סקריפטי הערכת JSB; נדרש בנייה נפרדת.

## 8. פרוטוקול סטטיסטי ומגבלות [D/I]
- אין אימון מחדש; ריצת אימון אחת לכל זרוע, ולכן שונות אימון אינה נכללת. אין להסיק אפקט אמיתי של +2.67pp.
- design effect מוערך 1.04 (כל 450) ו-1.16 (Hard-9) [V]; בסט המורחב עד reference אחד לסכמה, כך שאשכולות לא גדלים.
- ניתוח לפי אורך x קושי (12 תאים, כ-175 לתא) מתערבב עם ה-tier ולכן תיאורי בלבד. לא מגדירים קושי לפי ביצועי R0/R1.
- 2,100 אינו מבטיח מובהקות.

## 9. מימוש תשתית היצירה [V]
- מודולים: `extension_plan` (הקצאה, strata), `extension_pool` (בניית pool), `extension_run` (`ExtensionRun`: ledger, resume, מכסות, נעילה), `extension_check` (הרכבה ובדיקות זיהום), `build_extension_manifests.py`, `freeze_test_extension.py` (assemble ו-validate), `run_test_extension.py` (CLI).
- שערי איכות ללא שינוי: deterministic gates, `min_populated_fields` 2, grounding 0.9, round-trip 0.9, `max_build_attempts` 3, naturalize 2.
- fallback, resume ושחזוריות: ledger append-only עם אירועי start/finish; מועמד שהתחיל ולא הסתיים לא נשלח שוב אלא עם `--retry-interrupted`; Ctrl-C או SIGTERM ראשון מנקז מועמדים בביצוע ואז עוצר; `--max-llm-calls` חובה עם `--execute`; מניפסט קפוא ו-config מוצמדים ב-`run_state.json` (שינוי config מסרב להמשיך).
- מגני הקשר נפרדים לכל תפקיד (`ContextGuardProvider`): הפרומפט הכולל ועוד `max_tokens` חייבים להיכנס בחלון, אחרת `ContextOverflow` ללא קריאת מודל.

## 10. פקיעת ניסיון watsonx והאימות ההיסטורי
- [R] ניסיון IBM watsonx פג. `configs/test_extension_v2.json` (watsonx) אינו שמיש עוד ונשמר לשחזור היסטורי בלבד.
- [V] 4,000 הדוגמאות הנוספות ל-train נוצרו מקומית ב-BGU עם `ibm-granite/granite-4.0-h-small` (revision `b8c0982b...`) דרך vLLM ו-`OpenAIProvider`, 8 chunks מאומתים, בלי watsonx (watsonx שימש רק להרצות preview קטנות באוקטובר). ה-sha256 של `configs/scale_only_vllm_granite.json` שווה ל-`config_sha256` ב-`PROVENANCE.json`.
- [V] ה-3K המקוריים נוצרו עם gpt-oss-120b כבונה ו-Qwen3.5-397B-A17B-FP8 כולידטור (הגדרות מדויקות לא שוחזרו; `docs/original_generation_settings.md`).
- [U] job 23978734: אין זכר בריפו, בהיסטוריית git ובמסמכים. job 24014523: preempted ואז נכשל על נתיב לוג קיים (תוקן ע"י `RUN_ID=<job>-r<attempt>`).

## 11. בחירת המודלים [D]
- generator: `openai/gpt-oss-120b` (הבונה המקורית), MXFP4, כ-65GB אחרי החרגת `original/*` ו-`metal/*`; נכנס ל-GPU בודד של 96GB.
- validator: `Qwen/Qwen3.5-35B-A3B-FP8` (כ-43GB, thinking כבוי). המקורי (397B, כ-400GB) אינו אפשרי על GPU בודד.
- **סטייה מתודולוגית:** הוולידטור מוחלף במודל קטן יותר מאותה משפחה; אין טענת שקילות. שיעורי round-trip עשויים להיות שונים, והדבר חייב להופיע בדוח הסט.

## 12. ארכיטקטורת vLLM כפולת GPU [D/V]
- שני שרתי vLLM בלתי תלויים באותה משימת Slurm (`--gpus=rtx_pro_6000:2`): generator על ה-GPU הראשון ש-Slurm חושף, validator על השני; פורטים ומפתחות API נפרדים; `HF_HUB_OFFLINE=1`; ה-job לא מוריד מודלים.
- חלונות הקשר, לאחר מדידה על התבניות האמיתיות של כל 1,765 המועמדים (חסם עליון שמרני): 32,768 אינו מספיק (56 מועמדי long חורגים אצל ה-generator ב-`max_tokens` 8,192); 49,152 משאיר מועמד אחד חורג; לכן generator 65,536 (`max_tokens` 8,192) ו-validator 49,152 (`max_tokens` 4,096). ה-KV אינו צוואר בקבוק [I].
- מדידת זיכרון: ברירת מחדל `--mem=40G` (הורדה מ-64G בעקבות אזהרת המנהל), יומן cgroup ל-`memory.peak` בכל job; הגדלה רק לפי מדידה.
- נעילה ו-resume בין jobs: ספריית run יחידה וקבועה (`outputs/extended_test_v2/run1`); `run.lock` ישן מועבר (לא נמחק) רק אם הבעלים מת.
- קבצים חדשים: `slurm/extension_v2_dual_vllm.sbatch`, `slurm/extension_v2_dual_vllm_smoke.sbatch`, `slurm/lib_extension_v2_dual.sh`, `src/bgu_models.py` (check, latest, download, verify, resolve), `src/smoke_extension_servers.py`, `src/llm/openai/openai_usage_provider.py`, `src/analyze_extension_context.py`.

## 13. פריסה ותוצאות מאומתות בפועל
- ל-bundle של git מ-commit `b652e17b7006c00e4d1d734313788339d94b9786` נוצר clone חלקי (sparse) בתיקייה חדשה `~/ibm-benchson/extv2_root`; `~/ibm-benchson/r1_root` נשמר ללא שינוי (לא ריפו git) [R].
- [R] 34 קבצי הפריסה עברו sha256; חמשת הקבצים הקפואים עברו; ששת קבצי train/test ההיסטוריים תאמו בייט לבייט את קבצי ה-release (המקור נמצא ב-`~/ibm-benchson/r1_sources/release_7k/`).
- [R] הועבר קובץ נוסף, `configs/test_extension_v2_openai_compatible.json`, בגלל תלות של בדיקה.
- [R] dry run אישר בדיוק 1,664 דוגמאות חדשות; 38 בדיקות BGU עברו ב-BGU; תלויות Python (סביבת `benchson`, Python 3.13.18) ובדיקות תחביר Slurm עברו; vLLM 0.30.0 ו-PyTorch 2.13.0+cu130 זמינים; בקשת `sbatch --test-only` ל-2 GPU התקבלה.
- **[V, תוצאה סופית] הסוויטה המלאה המקומית על הקוד הסופי: 729 בדיקות, OK (139 שניות).** הספירה הקודמת (727) נעשתה לפני הוספת בדיקות הזיכרון ו-`verify`.
- [U] לא בוצעו: הקצאת GPU בפועל, הורדות, smoke, ייצור.

## 14. בעיות שנתקלנו בהן ופתרונן
- חבילת `langchain_core` חסרה בסביבת הבדיקה: ספק watsonx עובר ל-dicts פשוטים ללא ייבוא (פתרון).
- בדיקה e2e נכשלה כי הכלי השתמש בתיקיית frozen ברירת המחדל: הועבר `--frozen-dir` מפורש.
- בדיקה ישנה (`test_exclusions_and_reasons`) עודכנה לפי הכללים הנוכחיים.
- 32,768 טוקנים לא הספיקו: ראו סעיף 12. ניתוח ראשוני תת-דיווח על פרומפט הוולידטור (הוא נבנה רק אחרי grounding); נוסף בניית הפרומפט האמיתי ישירות עם תיאור ארוך הנחתי של 4,000 תווים [A].
- הניתוח לא יכול היה להימחק/להועבר ב-`outputs/`; נוסף `--overwrite` שכותב במקום לקובץ ניתוח שניתן לשחזור.
- אזהרת מנהל על הקצאת RAM מופרזת: 64G הוחלף ב-40G עם מדידה.
- `r1_root` אינו ריפו git: נוצרה תיקייה מבודדת חדשה.
- פקודת בדיקת ה-AST שלי בפריסה כללה ביטוי מיותר (`$BPY if False else`), והנתיב ההיסטורי של ה-release הונח כ-`r1_root/release_7k` בעוד שבפועל הוא ב-`r1_sources/release_7k`; בר דיווח שהבדיקות עברו אחרי התאמות [R].

## 15. חסמים פתוחים ובאגים ידועים
1. אישור מנהל האשכול לאחסון של כ-108GB משקלים (128GB עם מרווח); מכסה אישית לא אומתה (`quota -s` ריק, `lfs` לא מותקן) [U].
2. תאימות SM120 של gpt-oss-120b ב-vLLM 0.30.0 [U]; ייתכן שיידרשו flags של backend דרך `GEN_VLLM_EXTRA_ARGS`.
3. ה-revisions הנעוצים נלקחו מעותקים שמורים של דפי HF; יש להריץ `latest` ולהשוות, בלי להחליף אוטומטית [R].
4. פרסור reasoning: אם `content` של gpt-oss מכיל סמני harmony, נדרש `--reasoning-parser`. שורות "Reasoning: low/high" בפרומפטים עשויות לא להיות ממופות ל-effort [U].
5. מועמד אחד מתוך 1,765 מפיל את `_inject_error_info` ב-`TypeError` (הערך `type` של items הוא רשימה). הריצה תרשום `worker_error` ולא תנסה שוב; ההשפעה האפשרית על מכסה לא נבדקה, והבאג לא תוקן (מחוץ להיקף) [V].
6. `slurm/scale_only_vllm.sbatch` (היסטורי, לא נגענו) נכשל ב-`bash -n` בשורה 32 [V]; לא רלוונטי לתהליך הנוכחי.
7. סטיית הוולידטור (סעיף 11) תחייב דיווח; אין מדידה של השפעתה [U].
8. רישיונות מקורות GitHub/Glaive והמאגר הפרטי לא אומתו עצמאית [U].
9. `.idea/.name` מופיע כשונה ב-git; אינו חלק מהעבודה ואינו נכנס ל-commit.

## 16. שימור ושחזור הארטיפקטים הקפואים (ריפו נקי אינו מספיק)
**Clone נקי של Git אינו מאפשר לשחזר את כל התהליך.** הריפו שומר רק את הקוד, את התצורות ואת ארבעת הקבצים הקטנים של המניפסט (`FROZEN_SHA256SUMS.txt`, `generation_candidates.json`, `retained_originals.json`, `pool_build_report.json`). הקבצים הבאים אינם ב-Git ונדרשים להרצה: `generation_candidate_schemas.jsonl` (8.3MB, גופי סכמות ממקורות עם רישוי לא מאומת), `external_jsb_pool.json` (2.4MB, סט ההערכה החיצונית), קובצי ה-release (`release/scale-only-7k/*/{train,test}.jsonl`, כ-43MB) ו-`data_published/7962b0947f7d/reserved_schemas.json`. סכומי הביקורת ב-`FROZEN_SHA256SUMS.txt` מאפשרים לזהות הבדל, אך אינם משחזרים קובץ חסר.

מיקומי העותקים:
1. Mac: `/Users/bar/PycharmProjects/benchson/outputs/extended_test_v2/frozen/` (6 קבצים) ו-`release/`, `data_published/` באותו ריפו.
2. BGU: `~/ibm-benchson/extv2_root/outputs/extended_test_v2/frozen/` (הועתק ונבדק sha256 [R]); נתוני release היסטוריים ב-`~/ibm-benchson/r1_sources/release_7k/`.
3. גיבוי ארוז, נוצר ונבדק בשחזור ניסיוני ב-Mac: `outputs/extended_test_v2/backup/extv2_frozen_artifacts_2026-12-15.tar.gz` (כ-21MB, sha256 `246aee54212f4cc478ab23d67d3d3a5ba545d0499da689e53855102ac8fee6c6`, קובץ `.sha256` לצידו). הוא מכיל את תיקיית ה-frozen, את `context_requirements.json`, את `outputs/jsb_full_5bd0f46/` (JSONSchemaBench revision `5bd0f46...`), את `reserved_schemas.json` ואת ששת קבצי ה-release. [V] שחזור ניסיוני לתיקייה זמנית עבר את `FROZEN_SHA256SUMS.txt`.
4. **פעולה ידנית שנותרה:** להעתיק את הגיבוי (ואת קובץ ה-sha256) למיקום פרטי מחוץ למחשב הזה, למשל המאגר הפרטי `benchson-research/benchson-data-experiments` או אחסון מוסדי. זה אינו מבוצע אוטומטית ואין העלאה ל-Hugging Face במסגרת הסשן.

נוהל שחזור:
```bash
# א. מגיבוי (ריפו חדש/נקי כשהקוד כבר משוכפל)
cd <repo root>
shasum -a 256 -c <backup>/extv2_frozen_artifacts_2026-12-15.tar.gz.sha256        # sha256sum -c ב-Linux
tar -xkzf <backup>/extv2_frozen_artifacts_2026-12-15.tar.gz                       # -k: אינו דורס קבצים קיימים
(cd outputs/extended_test_v2/frozen && shasum -a 256 -c FROZEN_SHA256SUMS.txt)    # חמישה OK
# ב. מעותק ב-BGU: rsync מ-~/ibm-benchson/extv2_root/outputs/extended_test_v2/frozen/ ואימות באותו אופן
# ג. אם אין אף עותק: בנייה מחדש (דורש JSB revision 5bd0f4640badc6f3f02df796421d21cb0ca0b141 שיורד ידנית ל-outputs/jsb_full_5bd0f46/)
python3 src/build_extension_manifests.py --jsb-dir outputs/jsb_full_5bd0f46 --source-root <R1 inputs dir>
```
בנייה מחדש חייבת להפיק בדיוק את סכומי `FROZEN_SHA256SUMS.txt`; אחרת אין להריץ יצירה. [U] הפרמטרים המדויקים של הבנייה הסופית אינם מתועדים כשורת פקודה ב-Git (הם נרשמים ב-`pool_build_report.json` וב-`generation_candidates.json`), ובנייה מחדש מ-clone נקי לא נבדקה היום; נבדקה רק ריצה חוזרת זהה במחשב הקיים. לכן הגיבוי הארוז הוא מסלול השחזור המועדף.
