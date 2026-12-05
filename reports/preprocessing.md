**We should clean the dataset to match the test-set conventions, but never destroy valid source–target correspondence just to make the text look clean.**

- **Franco:** no Arabic-script text. Latin characters, Franco numerals, and ordinary ASCII punctuation are allowed.
- **Egyptian:** no English or other Latin-script words, including URLs and email addresses. Arabic text is allowed, along with ASCII punctuation and numeric characters before digit conversion.
- **Both columns:** retain ASCII and Arabic characters; remove emojis and unrelated non-Arabic Unicode characters.
- **Egyptian numbers and dates:** use Arabic-Indic digits (`٠١٢٣٤٥٦٧٨٩`).
- **Franco numerals:** preserve them because they may encode Arabic sounds.

Below are the cases we need to handle, including where automatic preprocessing is safe and where human review is necessary.

# **1. Arabic words inside Franco**

This is one of the most important cases because we need to remove the Arabic segment from the source and its corresponding content from the target.

### **Case A — Exact word correspondence**

Suitable for automatic cleaning

Original:

| Franco                    | Egyptian                |
| ------------------------- | ----------------------- |
| `ana 3ayez اروح el-gam3a` | `انا عايز اروح الجامعة` |

Proposed result:

| Franco               | Egyptian           |
| -------------------- | ------------------ |
| `ana 3ayez el-gam3a` | `انا عايز الجامعة` |

The source contains `اروح`, which is already Arabic. The corresponding target word is exactly the same, so we can confidently remove both.

### **Case B — Arabic source segment corresponds to a different Arabic expression**

Manual review

Original:

| Franco                    | Egyptian                |
| ------------------------- | ----------------------- |
| `ana 3ayez اروح el-gam3a` | `انا عايز اذهب للجامعة` |

Here, the source contains `اروح`, while the target uses `اذهب`.

We cannot simply search for an exact match in the target. We need to understand the correspondence.

The proposed approach is to flag this example for review. If the correspondence is clear, remove both segments. Otherwise, exclude the row if retaining the pair would create misleading supervision.

### **Case C — Multiple Arabic words in Franco**

Manual review unless correspondence is clear

Original:

| Franco                         | Egyptian                     |
| ------------------------------ | ---------------------------- |
| `ana عايز اروح el-gam3a bokra` | `انا عايز اروح الجامعة بكرة` |

There are two Arabic source segments: `عايز` and `اروح`.

If their corresponding target segments can be identified unambiguously, remove them from both columns:

```
Franco: ana el-gam3a bokra
Egyptian: انا الجامعة بكرة
```

However, if identifying the corresponding target segments requires guessing, we should not automate the deletion.

### **Case D — Arabic letters used inside an otherwise Latin word**

Manual review

Example:

```
Franco: ana 3ayez elجam3a
Egyptian: انا عايز الجامعة
```

This is not a complete Arabic word inside Franco. It is a mixed-script token.

We should not blindly delete the Arabic letters and turn `elجam3a` into `elam3a`. That would create a potentially corrupted source word.

Instead, flag the token. If the intended Franco spelling is clear from the context, we can correct it; otherwise, leave the row for review or exclude it.

**Current rule:** remove complete, identifiable Arabic words or phrases. Do not automatically delete individual Arabic letters embedded inside otherwise valid Franco tokens.

# **2. English words inside Egyptian**

The same principle applies in the opposite direction.

### **Case A — Exact correspondence**

Suitable for automatic cleaning

Original:

| Franco                    | Egyptian                |
| ------------------------- | ----------------------- |
| `ana 3andy meeting bokra` | `انا عندي meeting بكرة` |

Proposed result:

| Franco            | Egyptian        |
| ----------------- | --------------- |
| `ana 3andy bokra` | `انا عندي بكرة` |

The word `meeting` appears in both columns. Since it is clearly an English segment in the target and has an exact source counterpart, we remove both.

### **Case B — English word transliterated into Arabic**

Keep

Original:

| Franco                    | Egyptian              |
| ------------------------- | --------------------- |
| `ana 3andy meeting bokra` | `انا عندي ميتنج بكرة` |

Here, `ميتينج` is written using Arabic characters. It is an English-origin loanword, but it is not English text in the target.

**We should keep it.**

This distinction is important: we care about the script of the target, not the historical language from which a word originated.

Other examples we should preserve include:

- `كمبيوتر`
- `إنترنت`
- `تليفون`
- `ميتنج`

We should not try to remove every word with an English origin.

### **Case C — English word expressed differently in Franco**

Manual review

Original:

| Franco                       | Egyptian                       |
| ---------------------------- | ------------------------------ |
| `ana 3ayez ab3atlak el file` | `انا عايز ابعتلك the document` |

We suspect that `el file` and `the document` represent the same content, but they are not identical.

The correct treatment depends on the context. We should not assume that different expressions are always corresponding translations.

If the correspondence is clear, remove both segments. Otherwise, review the pair.

### **Case D — English technical terms and abbreviations**

Identify and remove from both sides when appropriate

Original:

| Franco                        | Egyptian                    |
| ----------------------------- | --------------------------- |
| `ana badros machine learning` | `انا بدرس machine learning` |

The target contains English, which is not expected in the test set.

Proposed result:

```
Franco: ana badros
Egyptian: انا بدرس
```

The same applies to terms such as `AI`, `CPU`, and `Python` when they appear as Latin-script words in the Egyptian target.

However, consider:

```
Franco: ana badros machine learning
Egyptian: انا بدرس تعلم الآلة
```

This is a valid pair according to the script requirements. We should preserve it because the target is already Arabic.

### **Case E — English names**

Review if the correspondence is unclear

Original:

| Franco                 | Egyptian            |
| ---------------------- | ------------------- |
| `Ahmed ro7 el madrasa` | `Ahmed راح المدرسة` |

The name `Ahmed` appears in English in the target. Since the test target should not contain English, it needs to be removed along with the source segment:

```
Franco: ro7 el madrasa
Egyptian: راح المدرسة
```

But:

| Franco                 | Egyptian           |
| ---------------------- | ------------------ |
| `Ahmed ro7 el madrasa` | `أحمد راح المدرسة` |

This is valid, so we preserve the name.

# **3. URLs, emails, usernames, and other special sequences**

These should be detected separately because they are not ordinary English words.

### **Case A — URL appears in both columns**

Suitable for automatic cleaning

```
Franco: ab3at el link https://example.com lel group
Egyptian: ابعت اللينك https://example.com للجروب
```

Proposed result:

```
Franco: ab3at lel group
Egyptian: ابعت للجروب
```

The URL can be removed from both sides.

### **Case B — Email address appears in the target only**

Check source correspondence

```
Franco: eb3atly 3al email
Egyptian: ابعتلي على ahmed@gmail.com
```

The target contains an email address, but the source only refers to an email generally.

We should remove the email address from the target. However, we should not automatically delete `email` from the source merely because it is nearby: it does not represent the actual email address.

The cleaned pair would be:

```
Franco: eb3atly 3al email
Egyptian: ابعتلي على
```

This illustrates why segment correspondence matters more than simply removing nearby words.

### **Case C — Username or hashtag**

Examples:

```
@ahmed
#GraduationProject
```

Remove these sequences when they appear as unwanted content. If the sequence has a corresponding occurrence in the other column, remove that too when the correspondence is clear.

We should also inspect punctuation surrounding them. For example, removing `@ahmed` from `بعتله:@ahmed` should not leave an awkward punctuation sequence.

# **4. Emojis and unrelated Unicode characters**

This category is different because we often do not need to match words between columns.

### **Case A — Emoji inside a sentence**

Automatic character removal

```
Franco: ana far7an 😊 awy
Egyptian: انا فرحان 😊 اوي
```

Proposed result:

```
Franco: ana far7an awy
Egyptian: انا فرحان اوي
```

We can remove the emoji independently from both columns.

### **Case B — Japanese or Chinese characters**

Automatic removal, subject to token integrity

```
Franco: ana 3ayez go こんにちは el makan
Egyptian: انا عايز اروح 你好 المكان
```

The unrelated scripts are not expected in either column, so we remove them.

However, we should be careful when unusual characters are embedded within a token:

```
Franco: el-maこんにちはkan
```

Removing only the Japanese characters would produce:

```
el-makan
```

That might be a valid correction, but it might also be an accidental reconstruction of a corrupted word.

We would initially flag such embedded-script tokens rather than automatically repairing them.

### **Case C — Non-Arabic symbols**

Examples include:

- `©`
- `™`
- `√`
- `π`
- `✓`

The TA's rule means these are not part of our permitted character set unless they are ASCII characters or Arabic characters.

We should identify them and remove them where safe.

There is one important exception to how we handle them: a symbol may carry meaningful content. For example, removing `π` from a mathematical expression could destroy information. In such a case, we should review the whole expression rather than delete the symbol and leave corrupted text.

### **Case D — Accented Latin characters**

Needs an explicit handling rule

Examples:

```
café
résumé
```

Characters such as `é` are Latin but non-ASCII.

A possible approach is to convert accented Latin letters to their ASCII equivalents (`é` → `e`) when the conversion is straightforward. Otherwise, flag the token.

This is an implementation detail we should measure during analysis, rather than assume every non-ASCII character can safely be deleted individually.

# **5. Arabic-specific characters and orthographic variations**

This deserves special attention because not every unusual-looking Arabic character is noise.

### **Case A — Arabic diacritics**

Preserve initially

Examples:

```
مُحَمَّد
محمّد
محمد
```

These forms differ in diacritics, but they are valid Arabic text.

Earlier EDA found that Arabic marks are common in the target, so we should preserving them in the initial preprocessing pipeline.

We can later investigate whether removing diacritics improves consistency and whether the evaluation metric is sensitive to them.

### **Case B — Different alef and ya forms**

Examples:

```
أحمد
احمد
إحمد
```

And:

```
على
علي
```

These are orthographic differences, and blindly replacing one form with another can change spelling or erase distinctions.

The recommendation is to **preserve the original forms** until we know how CER is calculated and whether the evaluator normalizes them.

### **Case C — Ta marbuta and ha**

Examples:

```
مدرسة
مدرسه
```

These variants appear in Arabic writing. They should not be treated as noise or automatically converted into one another in the first cleaning stage.

### **Case D — Arabic tatweel**

Example:

```
الســــلام
```

The tatweel character `ـ` is used to elongate Arabic writing.

Although it does not usually change the word's meaning, it is not essential for normal text representation.

We should measure its frequency and then removing it as a formatting character if it is confirmed to be merely decorative.

### **Case E — Persian or other Arabic-script characters**

Examples:

```
پ
چ
گ
ک
ی
```

These belong to Arabic-derived writing systems and may appear in foreign words, names, or other language content.

We would not automatically treat every character from the broader Arabic Unicode blocks as valid Egyptian Arabic. We should identify the individual characters and inspect their contexts.

**The important distinction:** keep actual Arabic content; do not assume every character in a Unicode block associated with Arabic is necessarily valid Egyptian text.

# **6. Numbers and dates**

This is a relatively straightforward transformation, but we still need to distinguish the columns.

### **Case A — Franco numerals representing Arabic sounds**

Preserve

```
3ayez
7abibi
5alas
```

These must remain unchanged.

We should never convert `3` into `٣` in Franco.

### **Case B — Western digits in Egyptian**

Automatic conversion

```
انا عندي 25 سنة
```

Becomes:

```
انا عندي ٢٥ سنة
```

### **Case C — Dates with separators**

Automatic conversion

```
15/09/2026
```

Becomes:

```
١٥/٠٩/٢٠٢٦
```

The separators remain unchanged.

### **Case D — Decimal numbers and percentages**

Automatic conversion

```
3.5
25%
-10
```

Become:

```
٣.٥
٢٥%
-١٠
```

### **Case E — Existing Arabic-Indic digits**

Preserve

```
٢٠٢٦
```

Already correct. We should not change it.

### **Case F — Mixed digit styles**

Example:

```
السنة 2026 وعدد الطلاب ٢٠٠
```

Becomes:

```
السنة ٢٠٢٦ وعدد الطلاب ٢٠٠
```

We can safely convert individual Western digits without affecting Arabic-Indic digits.

# **7. Franco spelling variations and capitalization**

Not every unusual spelling is noise. Franco has no universally enforced spelling convention, so we should avoid over-normalizing the source.

### **Case A — Different representations of the same Arabic sound**

Examples:

```
3ayez
3aiz
3ayz
```

Or:

```
7abibi
7abeby
7abibi
```

These are valid Franco spelling variations.

We should **not** rewrite all of them into one canonical spelling unless we have a clear, justified normalization rule.

Our character-level model should learn that multiple source spellings can correspond to similar Arabic outputs.

### **Case B — Franco numbers**

Examples:

| Digit | Common use            |
| ----- | --------------------- |
| `2`   | Hamza-related sound   |
| `3`   | ع                     |
| `5`   | خ                     |
| `6`   | ط                     |
| `7`   | ح                     |
| `8`   | غ in some conventions |
| `9`   | ص in some conventions |

Preserve them as written. Do not attempt to infer their meaning from a single character without considering context.

### **Case C — Uppercase and lowercase**

Examples:

```
Ana 3ayez
ana 3ayez
ANA 3AYEZ
```

We could convert Latin letters in Franco to lowercase to reduce unnecessary variation.

However,  we should measure capitalization first and retaining the original dataset. If capitalization is mostly inconsistent rather than meaningful, we can apply lowercase normalization to the source in the actual preprocessing stage.

We should also consider whether uppercase acronyms are present before applying this rule.

# **8. Whitespace, punctuation, and line breaks**

This is easy to underestimate.

Our previous alignment analysis showed that documents may contain different numbers of logical lines because of blank lines and paragraph formatting, even when their actual nonempty content corresponds.

### **Case A — Multiple spaces**

```
ana     3ayez     aroo7
```

Normalize to:

```
ana 3ayez aroo7
```

This is safe for ordinary text.

### **Case B — Tabs and line endings**

Normalize inconsistent line endings and tabs where appropriate.

We should preserve meaningful paragraph boundaries rather than collapsing the entire document into one line without evidence.

### **Case C — Punctuation**

Examples:

```
انا عايز اروح الجامعة!!!
انا عايز اروح الجامعة!
```

These are not necessarily different meanings, but punctuation can influence CER.

The recommendation is to preserve punctuation initially and normalize only clearly redundant whitespace or repeated punctuation if our analysis supports it.

### **Case D — Punctuation attached to noisy words**

Example:

```
Franco: ana 3ayez اروح, el-gam3a
Egyptian: انا عايز اروح، الجامعة
```

If we remove `اروح`, we should not leave the comma separated from its intended neighboring word.

The cleaning operation must handle the surrounding whitespace and punctuation sensibly.

# **9. Alignment problems and when to remove an entire row**

This is where we should be most conservative.

The previous manual review already showed examples where the two documents were not perfectly aligned: some target documents contained additional content, some source documents ended abruptly, and one pair was substantially unrelated.

We must not assume that the words or lines at matching positions correspond.

Consider these cases:

| Situation                                                            | Proposed treatment                                |
| -------------------------------------------------------------------- | ------------------------------------------------- |
| A clearly matched noisy word exists in both documents                | Remove both                                       |
| A noisy word exists in one side, but its counterpart is unclear      | Manual review                                     |
| Multiple noisy segments can be matched reliably                      | Remove matched segments                           |
| Removing a segment makes the remaining pair incomplete or misleading | Review or exclude the row                         |
| One document contains substantial unrelated content                  | Exclude the row                                   |
| A document is truncated but the remaining content is still paired    | Review whether the usable portion can be retained |
| Both documents become empty after cleaning                           | Exclude the row                                   |

### **Example: A pair that should be excluded**

```
Franco:
ana 3ayez aroo7 el madrasa

Egyptian:
التعليم في مصر وتاريخ الجامعات ...
```

Even if we remove all unusual characters, these two documents do not represent the same content.

We should not try to repair such a pair with token-level cleaning.

### **Example: A pair where partial cleaning is sufficient**

```
Franco:
ana 3ayez اروح el madrasa

Egyptian:
انا عايز اروح المدرسة
```

We can remove the matched Arabic word while retaining the rest of the pair.

**The recommendation:** whole-row removal should be the last resort, not the default.

# **10. Summary: proposed handling policy**

Here is the policy we would implement after the analysis notebook identifies the actual frequencies and examples.

| Case                                                   | Default action                               | Manual review?            |
| ------------------------------------------------------ | -------------------------------------------- | ------------------------- |
| Complete Arabic word in Franco, exact target match     | Remove both                                  | No                        |
| Arabic word in Franco with different target expression | Flag                                         | Yes                       |
| Arabic letter embedded inside a Franco word            | Flag                                         | Yes                       |
| English word in Egyptian, exact source match           | Remove both                                  | No                        |
| English word transliterated into Arabic                | Preserve                                     | No                        |
| English technical term in Egyptian                     | Remove with source counterpart               | Depends on correspondence |
| English name in Egyptian                               | Remove with source counterpart               | Depends on correspondence |
| URL/email in Egyptian                                  | Remove; remove source counterpart if present | Sometimes                 |
| Emoji                                                  | Remove the character                         | No                        |
| Japanese/Chinese/unrelated script                      | Remove; inspect embedded tokens              | Sometimes                 |
| Non-ASCII symbol                                       | Remove if it carries no necessary content    | Sometimes                 |
| Arabic diacritics                                      | Preserve initially                           | No                        |
| Arabic spelling variations                             | Preserve                                     | No                        |
| Arabic tatweel                                         | Analyze, then remove if decorative           | No, once verified         |
| Franco numerals                                        | Preserve                                     | No                        |
| Western digits in Egyptian                             | Convert to Arabic-Indic                      | No                        |
| Extra spaces                                           | Normalize                                    | No                        |
| Different paragraph structure                          | Preserve unless justified                    | Sometimes                 |
| Unreliable source–target correspondence                | Exclude row                                  | Yes                       |

# **11. How we should implement the manual-review mechanism**

Manual review shouldn't become an informal process where we inspect examples but lose track of decisions.

For every suspicious example, we should generate a record like this:

| Field             | Example            |
| ----------------- | ------------------ |
| `ID`              | 12345              |
| `noise_category`  | `arabic_in_franco` |
| `source_segment`  | `اروح`             |
| `target_segment`  | `اروح`             |
| `correspondence`  | `exact_match`      |
| `proposed_action` | `remove_both`      |
| `review_status`   | `pending`          |
| `review_decision` | Blank initially    |
| `review_notes`    | Blank initially    |

We should also save an audit trail of every automatic modification. That way, if cleaning causes a problem, we can trace it back to the original document.

We should use three levels of confidence:

Automatic

&#x20;High confidence: emojis, clearly unrelated characters, target digit conversion, redundant whitespace, and exact matched noisy segments.

Review

&#x20;Medium or low confidence: mixed-script tokens, non-exact segment correspondence, unusual symbols embedded in meaningful content, and ambiguous names or abbreviations.

Exclude

&#x20;Unreliable training pair: corrupted or unrelated documents, or examples where safe partial cleaning is not possible.
