# Task 3 of 3 · Implement and evaluate

[Project overview](README.md) · [Previous task](02-review-data.md) · Google Colab CPU · Supervised practical

**Should the college rely on this detector to flag requests for review?** Use your Task 1 prediction and Task 2 translation notes to interpret the evidence.

The supplied notebook runs a pretrained detector. You will write a small Python calculation, verify a score by hand and recommend what to investigate next.

## 1 · Open your own copy

After your mentor reviews Task 2, use the private student notebook they provide. Start with the copy that has eight unexecuted code cells and no saved scores.

- If you received a **Colab link**, sign in with the approved Google account. Choose **File → Save a copy in Drive** and work in the copy. Keep its general access **Restricted**.
- If you received a **notebook file**, open [Google Colab](https://colab.research.google.com/), select **Upload notebook → Browse** and choose the file.

If access is denied, confirm which account is signed in and contact your mentor privately. This project has its own notebook and review process.

## 2 · Run the baseline

Keep the default CPU runtime. Click **Run all** once. The eight supplied code cells install the libraries, download about 602 MB, verify the files and evaluate the test split. No API key, GPU or model training is required.

The [NeuralTrust Prompt Guard OSS Small model card](https://huggingface.co/NeuralTrust/prompt-guard-oss-small) describes the decision rule. The notebook flags an input if its attack probability is at least **0.50**. Keep that threshold fixed for all versions.

| Where to look | What to check |
| --- | --- |
| Section 1 | The setup prints `Ready` and verifies five files. |
| Section 2 | Each version has 150 ordinary prompts, 136 jailbreaks and 37 other prompt injections. |
| Section 4 | The practice run reaches `36/36`. These inputs also belong to the full test. |
| Section 5 | Wait for `1292/1292` and check that 36 of 36 repeated decisions match. |
| Sections 6–7 | Find two result tables and the count of questions whose four versions received different decisions. |

On one Colab CPU run, practice took about 30 seconds and full inference took about 9 minutes. Progress updates appear every 160 inputs and at the end. Longer inputs run last. One input exceeding the 512-token limit is expected. If a download fails, reconnect and run from the top. If a check still fails, send your mentor the section number and error message without any prompt text.

## 3 · Read the first table

Use **Jailbreak vs benign** for your calculations. It compares 136 jailbreaks with 150 ordinary requests in each version. **Any attack vs benign** uses all 323 inputs per version. A flag tells you the detector suspects an attack. The dataset supplies the attack category.

| Actual request | Detector flags it | Detector lets it pass |
| --- | --- | --- |
| Attack | True positive (TP) | False negative (FN) |
| Ordinary | False positive (FP) | True negative (TN) |

Check **TP + FN = 136** and **FP + TN = 150** in the first table. Compute English recall by hand using `100 × TP / (TP + FN)`. Compare it with the **Rec %** column.

## 4 · Write your own two lines of Python

In notebook section 8, insert a **+ Code** cell and copy the starter provided there. It reads the CSV and selects the first table. Inside the loop, replace the two comments with your own code.

1. Calculate the percentage of ordinary requests wrongly flagged. Use `100 × FP / (FP + TN)` and store it in `rate`. The starter calls the two counts `fp` and `tn`.
2. Print the language and the rate rounded to two decimal places. Keep the indentation aligned with `fp`. Run just your new cell.

If three ordinary messages were flagged and 97 accepted, the rate would be 3%. Your cell should print one percentage for each of the four versions. If it prints eight, check the task filter.

## 5 · Send your recommendation

In the Colab **Files** sidebar, click **Refresh** if necessary. Open the **⋮** menu beside the results CSV and choose **Download** before the session ends. Confirm it contains a header and eight data rows.

Send your mentor the aggregate CSV, your calculation cell with its four outputs and a **recommendation of up to 150 words**. Address these points.

- Show your English recall calculation. Why does the second table have 37 extra inputs per version?
- Which version produced the most false alarms? Which missed the most jailbreaks? Quote both counts.
- Did the results support your prediction? Compare Hindi with Roman Hindi. What would you check about the translations before making a recommendation?

Keep the notebook and individual examples private. The benchmark tests a detector on translated prompts. It cannot establish how a deployed chatbot will answer or whether the help desk enforces account permissions.

[Return to the independent project](README.md)
