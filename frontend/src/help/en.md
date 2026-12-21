## What is Document Intelligence for?

With Document Intelligence you search and question your own documents. You load
files into a collection and ask questions about them. An AI model answers and
names the passages it relies on. Document Intelligence also analyses the
documents, for example for names and topics. You put together what you need from
all this in a report.

## First steps

1. Open **Ingest** on the left.
2. Enter a name under **Collection**. Document Intelligence creates the
   collection.
3. Drag your files into the area below and click the **Ingest** button.
4. Wait until the ingest has finished. Document Intelligence then selects the
   collection.
5. Open **Chat** and ask your first question.

## The collection

At the top left is the collection you are working in. Click its name to switch to
another one. Documents, chats, analyses and reports always belong to one
collection. You see only those of the selected one.

- Create a collection of its own for each case. The answers then come only from
  the documents that belong to it.
- When you switch, Document Intelligence closes the open chat. You find it again
  under **Sessions** when you switch back.
- To delete the collection, point at its name and click the trash icon. This also
  deletes its documents, chats and reports. It cannot be undone. You cannot
  delete single documents.

## Importing files

1. Open **Ingest** and enter a new name under **Collection**. If you choose an
   existing collection, the files are added to it.
2. Drag files or a folder into the area, or click it.
3. Choose what Document Intelligence should create in addition. A click switches
   an analysis on or off:
   - **Entities** finds names, for example of people and places.
   - **Hate speech** marks passages that could be hate speech.
   - **Summary** summarizes the collection. This takes the longest.
   - **Topics** sorts the passages by topic. This choice appears only if it is
     set up for you.
4. Click the **Ingest** button.

Document Intelligence reads PDF and Word files (`.docx`), text files, tables and
images. It turns audio and video into text if this is set up for you. It skips
other file types.

### During the import

- While the files are uploading, the tab must not be reloaded or closed. If the
  upload stops, choose the same files again. What has already arrived is not sent
  again.
- After that the server carries on by itself. You can leave the page. You see the
  progress under **Ingest jobs**.
- **Abort** stops an import. Files that are already finished stay in the
  collection.
- Files that are already in the collection are skipped. You cannot add
  **Entities** and **Hate speech** for them afterwards. You can create a
  **Summary** and **Topics** later under **Analysis**.

## Viewing documents

**Documents** shows all files of the collection. Point at a row and two icons
appear:

- **Preview document** opens the file.
- **Download this source as an extract (ZIP)** downloads its content as text.

Under **Data extracts**, **Build extract** creates the text of the whole
collection: document text, transcripts and image descriptions. This carries on
when you leave the page. Download the finished extract with **Download extract
(ZIP)**.

While a chat is open, **Download session sources (ZIP)** at the top right
downloads the files it names as sources.

## Asking questions

Under **Chat**, type your question into the field at the bottom and click
**Send** or press Enter. Shift and Enter start a new line. You can ask follow-up
questions: Document Intelligence knows the chat so far.

**New chat** starts afresh. Earlier chats are on the left under **Sessions**.
Point at a chat to delete it with the trash icon.

### Checking the answer

- The raised numbers in the text refer to the **Sources** below the answer. Click a
  source to see the passage. **Preview document** opens the file.
- If the passage is in another language, point at it and click **Translate**.
- The answer is compared with the sources, and the result is shown below it: a
  green check when they match, a red cross when they may differ. Click the line
  to learn more. “Response validation unavailable” means that Document
  Intelligence did not compare them.
- When you ask for a judgement, the model also gives an assessment of its own. It
  is marked in the text and is not checked against the sources.

**Copy answer** copies the text. **Download** above the chat saves the whole chat
as a text file.

### Choosing what Document Intelligence answers from

Several icons are at the top right above the chat. Point at an icon to see what it
does and how it is set.

- **Answer from** switches with each click between **Everything**, **Documents** and
  **Images**.
- The icon next to it sets whether Document Intelligence takes your earlier
  questions into account. With **Last message only (stateless)** it does not,
  and the answer is not saved in the chat.
- **Filters** narrows down the sources, for example by date. First tick **Enable
  metadata filters**. The filters also apply to new chats until you remove the tick.

The brain next to **Send** switches **Reasoning** on. The model then thinks before
it answers. This takes longer.

### Finding and selecting passages

To the right of the chat you search for words. If the search is closed, open it
with **Show the search panel**. Document Intelligence shows passages that
contain all the words. Under **Search in** you can choose **Author**,
**Network** or **UUID** instead of **Text**.

Click one or more results and Document Intelligence answers only from these
passages. How many there are is shown above the chat. The cross next to it
clears the selection.

### Many questions at once

1. Write the questions into a text file (`.txt`), one question per line.
2. Click the paper clip next to the input field and choose the file.
3. Check the details and click **Run questions**.

Document Intelligence answers each question on its own and writes all answers
into a new chat. You can close the page meanwhile.

## Viewing analyses

Under **Analysis** you find:

- **Entities**: Choose an entity in the list. Document Intelligence shows every
  passage it appears in. You can search and sort the list, and narrow it to one
  category. More entities load as you scroll down the list. **Graph** shows which entities are connected.
- **Hate speech**: The marked passages with category and reason. The buttons above
  them show how many findings each category has. Click one to see only that
  category.
- **Summary**: **Generate** or **Refresh** has it written anew. This can take a few
  minutes.
- **Topics**: What the collection is about. **Ask in chat** opens a new chat that
  considers only this topic.

### Going through findings

Under **Entities** and **Hate speech** the findings are arranged by document.
Click a document to open or close its findings. If all findings come from a single
document, its name stands at the top beside the count. To see all findings in one list,
choose another arrangement than **By document**, for example **Newest first**.

To narrow the findings down:

- **Search findings**: Searches the text, the file name and the author details,
  and under **Hate speech** also the reason. Matches are highlighted in the text.
- **All documents**: Choose a single document here. The choice appears only when
  the findings come from more than one document.
- **Hide already added**: Hides findings that the selected report already holds,
  so you see what is left to go through. **Show already added** brings them back.
- **Reset filters**: Shows all findings again.

Findings that the selected report already holds have a coloured background. How many
there are stands at the top beside the number of findings.

You can also go through the findings by keyboard. Click into a finding first:

- The up and down arrows move to the previous or next finding.
- Enter or Space adds the finding to the report, or takes it out again. On a
  document, the key opens or closes its findings.
- The right and left arrows unfold and fold long text.

Above the findings are also **Translate all findings**, **Add all findings to
report** and **Export CSV**. They apply to all findings, including those not shown
yet. Once you have narrowed the findings down, they apply only to the filtered
ones, and their labels say how many there are.

## Putting together a report

1. Click **Add to report** on an answer, a finding, the summary or the topics.
   The item goes into the report you have selected under **Report**. If none is
   selected, Document Intelligence creates a new one.
2. Open **Report** and fill in **Title**, **Operator** and **File reference**.
3. Arrange the items with the arrows and add notes to them.
4. Click **Download** and choose a format. A **PDF** is created in the background
   and downloads as soon as it is ready.

The report keeps each item as it was when you added it. An icon with a check mark
shows that something is already **In report**. Click it again to take it out. To add
a whole chat, use **Add the whole chat to report** above the chat.

## Overview and automatic deletion

The **Dashboard** shows the most frequent entities and the latest chats of the
collection.

If **Automatic deletion** is shown there, Document Intelligence deletes
documents a fixed time after their import. Chats, reports and extracts based on
them go too. What is due soon is listed there with its date. You cannot extend
the period. Download what you must keep before then.

## Stating a purpose

In the header at the top, you state what you are using the app for:

1. Click **No purpose stated** or **Purpose required**.
2. Enter a **Case reference**, a **Reason**, or both.
3. Click **Save**.

The purpose applies to everything you do in Document Intelligence from then on
and is recorded with it. Change it when you move on to other work. While the
header says **Purpose required**, Document Intelligence asks for it before some
actions.

## Good to know

- Check important statements against the sources. The AI model can make mistakes
  or miss something. If Document Intelligence finds nothing, that does not mean
  the documents say nothing about it.
- A model also detects **Entities**, **Hate speech** and **Topics**. It marks some
  things wrongly and misses others.
- Other users do not see your collections, chats and reports. Administrators can
  access them. This is recorded.
- Translations are not stored. They stay in the report if you translate the
  passage first and then add it.

## When something does not work

| What you see | What you can do |
|---|---|
| The **Ingest** button cannot be clicked | Enter a **Collection** and choose at least one file. |
| **Failed** on an import | Import the files again. Document Intelligence skips what is already finished. |
| A file is missing under **Documents** | The file type is not supported, or nothing was found in the file. Save it as a PDF, for example, and import it again. |
| “Live updates disconnected” | The import carries on. Click **Reconnect**. |
| “Select a collection before chatting” | Choose a collection at the top left. |
| “The request is too large for the model” | Ask a shorter question or select fewer passages. |
| “That selection is larger than the answer can hold” | Deselect some results in the search. |
| “This answer did not finish” | The connection broke off or an error occurred. Ask the question again. |
| “No chunk matches every keyword in the chosen field” | Search for fewer words and check the filters. |
| “This collection has no search index yet” | Contact support. Questions in the chat still work. |
| “Service unreachable” | Check your connection and try again later. |

If you are stuck, contact support. You find the contact on the portal's start
page under **Report a problem**. **Apps** at the top left takes you there.
