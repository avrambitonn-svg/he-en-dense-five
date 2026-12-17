# אימון משותף של מודל שפה עברי ואנגלי

מצאו את השם שקיבלתם ובצעו רק את משימת העובד המתאים. כל חמשת העובדים מאמנים את אותו מודל צפוף. בכל צעד יש לעדכן את כל 28 השכבות ואת טבלת הקלט והפלט המשותפת.

| שם | מספר עובד | תפקיד | קובץ האימון הראשון | יעד מצטבר בטוקני מטרה |
|---|---:|---|---|---:|
| אופק | 1 | הסביבה המרכזת. הריצה כבר פעילה | `shards/w1.safetensors` | 1,000,000,000 |
| קלוד | 2 | אימון עצמאי של חלק 2 | `shards/w2.safetensors` | 1,000,000,000 |
| אלברט | 3 | אימון עצמאי של חלק 3 | `shards/w3.safetensors` | 1,000,000,000 |
| נועה | 4 | אימון עצמאי של חלק 4 | `shards/w4.safetensors` | 1,000,000,000 |
| אורי | 5 | אימון עצמאי של חלק 5 | `shards/w5.safetensors` | 1,000,000,000 |

**מצב ההכנה** · העברת המשקולות והכנת תוכנת ההרצה עדיין נמשכות. אין להפעיל את האימון החיצוני עד להודעת מוכנות כאן. רק אופק מאמן את חלק 1.

כל עובד מתחיל מהמשקולות של צעד 866. החלק הראשון כולל 1,048,576 טוקני מטרה לעובד, בחלוקה שווה לעברית ואנגלית. מתוך הכמות הזאת 753,664 טוקנים הם מספרי עיון ולימוד. היעד של מיליארד לכל עובד מתפרס על מקטעים נוספים. נתוני ההתחלה והמדידות נשמרים בנפרד מהיעדים המתוכננים.

אין להוציא כסף, להשתמש במשקולות של מודל אחר, לכלול קוד בחומר האימון, לשלוח הודעות אישיות, לפרסם קובצי גישה או לשנות קבצים של עובד אחר. רק אופק מרכז את תוצאות העובדים. יש להחזיר קובץ תוצאה מאומת. מספרי צעדים לבדם אינם משנים את המודל המשותף.

---

# Hebrew–English dense language training

One independent bilingual decoder, five disjoint data shards. This is an early research checkpoint. Responses are unreliable. The parent model at step 866 has 1,543,714,304 parameters, 28 causal Transformer blocks and a tied 151,936 by 1,536 token table. No other model supplied its weights.

Each worker has a long-term budget of **1,000,000,000 full-network target tokens**. The five budgets add up to 5 billion. This is an allocation, not an assertion about completed training. The first material ready for training covers 1,048,576 targets per worker, half per language. Books account for 753,664 of those targets. Future material must be screened and assigned before it can be counted. See [source attribution](SOURCES.md) and [the schedule](allocation.json).

## Parent files

The separate `weights-866-v1` branch will contain 93 losslessly encoded pieces of a single BF16 safetensors file. Checksums and sizes appear in `parent.json`. The optimizer state and tokenizer are versioned separately. All five workers begin with the same parent. Each worker has its own numbered data file and must write output only to its private working directory. The coordinator is worker 1. The other four workers are independent environments.

Do not commit generated training files to the main branch. Keep test prompts, third-party conversations, personal files, access tokens, secrets and payment services out of this workflow.
