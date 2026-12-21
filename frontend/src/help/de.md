## Überblick

Mit Document Intelligence erschließen Sie den Inhalt Ihrer eigenen Dokumente.
Sie importieren Dateien in eine Sammlung und stellen Fragen dazu. Ein KI-Modell
beantwortet die Fragen und nennt die Textstellen, auf die es sich stützt.
Darüber hinaus lassen sich die Dokumente auswerten, zum Beispiel nach Namen und
Themen. Wichtige Ergebnisse stellen Sie in einem Bericht zusammen.

## Erste Schritte

1. Öffnen Sie in der Seitenleiste **Datenimport**.
2. Geben Sie unter **Sammlung** einen Namen ein. Die Sammlung wird automatisch
   angelegt.
3. Ziehen Sie Ihre Dateien in das Feld darunter und klicken Sie auf
   **Importieren**.
4. Warten Sie, bis der Import abgeschlossen ist. Die Sammlung wird danach
   automatisch ausgewählt.
5. Öffnen Sie **Chat** und stellen Sie Ihre erste Frage.

## Mit Sammlungen arbeiten

Oben in der Seitenleiste sehen Sie, in welcher Sammlung Sie gerade arbeiten.
Klicken Sie auf den Namen, um die Sammlung zu wechseln. Dokumente, Chats,
Auswertungen und Berichte gehören immer zu einer Sammlung. Angezeigt werden nur
die Inhalte der ausgewählten Sammlung.

- Legen Sie für jeden Vorgang eine eigene Sammlung an. So beruhen die Antworten
  nur auf den zugehörigen Dokumenten.
- Beim Wechsel der Sammlung wird der geöffnete Chat geschlossen. Sobald Sie
  zurückwechseln, finden Sie ihn unter **Sessions** wieder.
- Um die Sammlung zu löschen, bewegen Sie den Mauszeiger auf ihren Namen und
  klicken auf das Papierkorbsymbol. Dabei werden auch die zugehörigen Dokumente,
  Chats und Berichte gelöscht. Das lässt sich nicht rückgängig machen. Einzelne
  Dokumente können nicht gelöscht werden.

## Dateien importieren

1. Öffnen Sie **Datenimport** und geben Sie unter **Sammlung** einen neuen Namen
   ein. Wählen Sie stattdessen eine vorhandene Sammlung aus, werden die Dateien
   dort hinzugefügt.
2. Ziehen Sie Dateien oder einen Ordner in das Feld. Alternativ klicken Sie
   darauf und wählen die Dateien aus.
3. Legen Sie fest, welche Auswertungen zusätzlich erstellt werden sollen. Mit
   einem Klick schalten Sie eine Auswertung ein oder aus:
   - **Entitäten** erkennt Namen, zum Beispiel von Personen und Orten.
   - **Hatespeech** markiert Textstellen, die Hassrede enthalten könnten.
   - **Zusammenfassung** fasst den Inhalt der Sammlung zusammen. Diese
     Auswertung dauert am längsten.
   - **Themen** ordnet die Textstellen nach Themen. Diese Auswertung wird nur
     angezeigt, wenn sie in Ihrer Umgebung eingerichtet ist.
4. Klicken Sie auf **Importieren**.

Unterstützt werden PDF- und Word-Dateien (`.docx`), Textdateien, Tabellen und
Bilder. Audio- und Videodateien werden transkribiert, sofern diese Funktion in
Ihrer Umgebung eingerichtet ist. Andere Dateitypen werden übersprungen.

### Während des Imports

- Solange Dateien hochgeladen werden, dürfen Sie den Tab weder neu laden noch
  schließen. Bricht der Vorgang ab, wählen Sie dieselben Dateien erneut aus.
  Bereits übertragene Dateien werden nicht noch einmal gesendet.
- Nach dem Hochladen läuft die Verarbeitung auf dem Server weiter. Sie können
  die Seite verlassen. Den aktuellen Stand sehen Sie unter **Importläufe**.
- **Abbrechen** beendet einen Import vorzeitig. Bereits verarbeitete Dateien
  bleiben in der Sammlung.
- Dateien, die bereits in der Sammlung enthalten sind, werden übersprungen.
  **Entitäten** und **Hatespeech** lassen sich für diese Dateien nicht
  nachträglich ermitteln. **Zusammenfassung** und **Themen** können Sie später
  unter **Analyse** erstellen.

## Dokumente ansehen

Unter **Dokumente** sind alle Dateien der Sammlung aufgeführt. Wenn Sie den
Mauszeiger auf eine Zeile bewegen, erscheinen zwei Symbole:

- **Dokument-Vorschau** öffnet die Datei.
- **Diese Quelle als Auszug herunterladen (ZIP)** lädt den Inhalt der Datei als
  Text herunter.

Im Bereich **Datenauszüge** erzeugt **Auszug erstellen** einen Textauszug der
gesamten Sammlung mit Dokumenttexten, Transkripten und Bildbeschreibungen. Der
Vorgang läuft weiter, auch wenn Sie die Seite verlassen. Den fertigen Auszug
laden Sie über **Auszug herunterladen (ZIP)** herunter.

Ist ein Chat geöffnet, laden Sie oben rechts über **Session-Quellen
herunterladen (ZIP)** die Dateien herunter, die darin als Quellen genannt
werden.

## Fragen stellen

Geben Sie Ihre Frage unter **Chat** in das Eingabefeld ein und klicken Sie auf
**Senden** oder drücken Sie die Eingabetaste. Mit der Tastenkombination
Umschalt+Eingabe fügen Sie einen Zeilenumbruch ein. Rückfragen sind möglich, da
der bisherige Chat berücksichtigt wird.

Mit **Neuer Chat** beginnen Sie von vorn. Frühere Chats finden Sie in der
Seitenleiste unter **Sessions**. Um einen Chat zu löschen, bewegen Sie den
Mauszeiger darauf und klicken auf das Papierkorbsymbol.

### Antworten prüfen

- Die hochgestellten Zahlen im Text verweisen auf die **Quellen** unter der
  Antwort. Klicken Sie auf eine Quelle, um die Textstelle anzuzeigen. Über
  **Dokument-Vorschau** öffnen Sie die zugehörige Datei.
- Liegt die Textstelle in einer anderen Sprache vor, bewegen Sie den Mauszeiger
  darauf und klicken auf **Übersetzen**.
- Die Antwort wird mit den Quellen abgeglichen. Ein grüner Haken unter der
  Antwort bedeutet, dass beide übereinstimmen. Ein rotes Kreuz weist auf eine
  mögliche Abweichung hin. Klicken Sie auf die Zeile, um Einzelheiten
  anzuzeigen. Bei „Antwortvalidierung nicht verfügbar“ hat kein Abgleich
  stattgefunden.
- Bitten Sie um eine Bewertung, gibt das Modell zusätzlich eine eigene
  Einschätzung ab. Diese ist im Text gekennzeichnet und wird nicht mit den
  Quellen abgeglichen.

**Antwort kopieren** kopiert den Text in die Zwischenablage. **Herunterladen**
oberhalb des Chats speichert den gesamten Chat als Textdatei.

### Grundlage der Antworten festlegen

Rechts oberhalb des Chats stehen mehrere Symbole. Bewegen Sie den Mauszeiger auf
ein Symbol, um dessen Funktion und aktuelle Einstellung anzuzeigen.

- **Antworten aus** wechselt mit jedem Klick zwischen **Allem**, **Dokumenten**
  und **Bildern**.
- Das Symbol daneben legt fest, ob Ihre früheren Fragen berücksichtigt werden.
  Bei **Nur aktuellste Nachricht (stateless)** ist das nicht der Fall. Die
  Antwort wird dann auch nicht im Chat gespeichert.
- **Filter** schränkt die Quellen ein, zum Beispiel nach Datum. Setzen Sie dazu
  zuerst das Häkchen bei **Metadatenfilter aktivieren**. Die Filter gelten auch
  für neue Chats, bis Sie das Häkchen wieder entfernen.

Über das Gehirnsymbol neben **Senden** schalten Sie **Reasoning** ein oder aus.
Ist es eingeschaltet, durchdenkt das Modell die Frage, bevor es antwortet. Das
verlängert die Antwortzeit.

### Textstellen suchen und auswählen

Rechts neben dem Chat durchsuchen Sie die Sammlung nach Begriffen. Ist der
Suchbereich geschlossen, öffnen Sie ihn über **Suchbereich einblenden**.
Gefunden werden Textstellen, die alle eingegebenen Begriffe enthalten. Unter
**Suchen in** können Sie statt **Text** auch **Autor**, **Netzwerk** oder
**UUID** auswählen.

Klicken Sie auf einen oder mehrere Treffer, um die Antworten auf diese
Textstellen zu beschränken. Die Anzahl der ausgewählten Textstellen wird
oberhalb des Chats angezeigt. Das Kreuz daneben hebt die Auswahl auf.

### Fragenlisten verwenden

1. Erstellen Sie eine Textdatei (`.txt`) mit einer Frage pro Zeile.
2. Klicken Sie auf die Büroklammer neben dem Eingabefeld und wählen Sie die
   Datei aus.
3. Prüfen Sie die Angaben und klicken Sie auf **Fragen ausführen**.

Jede Frage wird für sich beantwortet. Die Antworten erscheinen nacheinander in
einem neuen Chat. Sie können die Seite währenddessen schließen.

## Auswertungen ansehen

Unter **Analyse** stehen folgende Auswertungen zur Verfügung:

- **Entitäten**: Wählen Sie in der Liste eine Entität aus, um alle zugehörigen
  Textstellen anzuzeigen. Die Liste lässt sich durchsuchen, sortieren und auf
  eine Kategorie eingrenzen. Weitere Entitäten werden geladen, wenn Sie in der
  Liste nach unten scrollen. Unter **Graph** sehen Sie, welche Entitäten
  miteinander verbunden sind.
- **Hatespeech**: Hier finden Sie die markierten Textstellen mit Kategorie und
  Begründung. Die Schaltflächen darüber zeigen, wie viele Funde es je Kategorie
  gibt. Ein Klick darauf zeigt nur diese Kategorie.
- **Zusammenfassung**: Über **Erstellen** oder **Aktualisieren** lassen Sie die
  Zusammenfassung neu schreiben. Das kann einige Minuten dauern.
- **Themen**: Hier sehen Sie, welche Themen in der Sammlung vorkommen. **Im Chat
  fragen** öffnet einen neuen Chat, der nur das jeweilige Thema berücksichtigt.

### Funde sichten

Bei **Entitäten** und **Hatespeech** stehen die Funde nach Dokumenten geordnet.
Klicken Sie auf ein Dokument, um seine Funde auf- oder zuzuklappen. Stammen alle
Funde aus einem einzigen Dokument, steht dessen Name oben neben der Anzahl. Möchten Sie
alle Funde in einer gemeinsamen Liste sehen, wählen Sie statt **Nach Dokument**
eine andere Anordnung, zum Beispiel **Neueste zuerst**.

So grenzen Sie die Funde ein:

- **Funde durchsuchen**: Sucht im Text, im Dateinamen und in den Angaben zum
  Autor, bei **Hatespeech** auch in der Begründung. Treffer werden im Text
  hervorgehoben.
- **Alle Dokumente**: Hier wählen Sie ein einzelnes Dokument aus. Die Auswahl
  erscheint nur, wenn die Funde aus mehreren Dokumenten stammen.
- **Hinzugefügte ausblenden**: Blendet Funde aus, die schon im ausgewählten
  Bericht stehen. So sehen Sie, was noch zu sichten ist. Mit **Hinzugefügte
  einblenden** zeigen Sie sie wieder an.
- **Filter zurücksetzen**: Zeigt wieder alle Funde.

Funde, die schon im ausgewählten Bericht stehen, sind farbig hinterlegt. Wie viele
es sind, steht oben neben der Anzahl der Funde.

Sie können die Funde auch mit der Tastatur sichten. Klicken Sie dazu in einen Fund:

- Pfeil auf und ab wechselt zum vorigen oder nächsten Fund.
- Enter oder die Leertaste übernimmt den Fund in den Bericht oder entfernt ihn
  wieder. Bei einem Dokument klappt die Taste dessen Funde auf oder zu.
- Pfeil rechts und links klappt langen Text auf und zu.

Oberhalb der Funde finden Sie außerdem die Funktionen **Alle Funde übersetzen**,
**Alle Funde zum Bericht hinzufügen** und **CSV exportieren**. Sie gelten für
sämtliche Funde, auch für noch nicht angezeigte. Haben Sie die Funde
eingegrenzt, gelten sie nur für die gefilterten Funde. Die Beschriftung nennt
dann deren Anzahl.

## Berichte zusammenstellen

1. Klicken Sie bei einer Antwort, einem Fund, der Zusammenfassung oder den
   Themen auf **Zu Bericht hinzufügen**. Der Eintrag wird in den Bericht
   übernommen, der unter **Bericht** ausgewählt ist. Ist kein Bericht
   ausgewählt, wird automatisch ein neuer angelegt.
2. Öffnen Sie **Bericht** und füllen Sie **Titel**, **Bearbeiter/-in** und
   **Aktenzeichen** aus.
3. Ordnen Sie die Einträge mit den Pfeilen an und ergänzen Sie bei Bedarf
   Notizen.
4. Klicken Sie auf **Herunterladen** und wählen Sie ein Format aus. Ein **PDF**
   wird im Hintergrund erstellt und heruntergeladen, sobald es fertig ist.

Jeder Eintrag bleibt so erhalten, wie er beim Hinzufügen war. Ein Symbol mit
Haken (**Im Bericht**) kennzeichnet Inhalte, die bereits übernommen wurden.
Klicken Sie erneut darauf, um den Eintrag wieder zu entfernen. Einen
vollständigen Chat übernehmen Sie oberhalb des Chats über **Ganzen Chat zum
Bericht hinzufügen**.

## Dashboard und automatische Löschung

Das **Dashboard** zeigt die häufigsten Entitäten und die letzten Chats der
Sammlung.

Wird dort **Automatische Löschung** angezeigt, werden Dokumente nach Ablauf
einer festen Frist ab dem Import gelöscht. Chats, Berichte und Auszüge, die
darauf beruhen, werden ebenfalls gelöscht. Anstehende Löschungen sind mit Datum
aufgeführt. Die Frist lässt sich nicht verlängern. Laden Sie Inhalte, die Sie
weiterhin benötigen, rechtzeitig herunter.

## Zweck angeben

In der Kopfzeile geben Sie an, zu welchem Zweck Sie Document Intelligence
nutzen:

1. Klicken Sie auf **Kein Zweck angegeben** oder **Zweck erforderlich**.
2. Geben Sie ein **Aktenzeichen**, eine **Begründung** oder beides ein.
3. Klicken Sie auf **Speichern**.

Der Zweck gilt für alle nachfolgenden Aktionen in Document Intelligence und wird
mit ihnen protokolliert. Passen Sie ihn an, sobald Sie an einem anderen Vorgang
arbeiten. Wird **Zweck erforderlich** angezeigt, werden Sie bei Aktionen, die
eine Angabe voraussetzen, dazu aufgefordert.

## Hinweise zur Nutzung

- Prüfen Sie wichtige Aussagen anhand der Quellen. Das KI-Modell kann Fehler
  machen oder Inhalte übersehen. Auch wenn zu einer Frage nichts gefunden wird,
  können die Dokumente entsprechende Angaben enthalten.
- Auch **Entitäten**, **Hatespeech** und **Themen** werden von einem Modell
  erkannt. Einzelne Textstellen können zu Unrecht markiert oder übersehen
  werden.
- Andere Nutzerinnen und Nutzer können Ihre Sammlungen, Chats und Berichte nicht
  einsehen. Die Administration kann darauf zugreifen. Solche Zugriffe werden
  protokolliert.
- Übersetzungen werden nicht gespeichert. Soll eine Übersetzung im Bericht
  erscheinen, übersetzen Sie die Textstelle, bevor Sie sie hinzufügen.

## Hilfe bei Problemen

| Problem | Lösung |
|---|---|
| **Importieren** lässt sich nicht anklicken | Geben Sie eine **Sammlung** an und wählen Sie mindestens eine Datei aus. |
| Ein Import wird als **Fehlgeschlagen** angezeigt | Importieren Sie die Dateien erneut. Bereits verarbeitete Dateien werden übersprungen. |
| Eine Datei fehlt unter **Dokumente** | Der Dateityp wird nicht unterstützt oder die Datei enthält keinen lesbaren Inhalt. Speichern Sie sie zum Beispiel als PDF und importieren Sie sie erneut. |
| „Live-Aktualisierung getrennt“ | Der Import läuft weiter. Klicken Sie auf **Neu verbinden**. |
| „Wählen Sie eine Sammlung aus, bevor Sie einen Chat starten“ | Wählen Sie oben in der Seitenleiste eine Sammlung aus. |
| „Die Anfrage ist zu groß für das Modell“ | Stellen Sie eine kürzere Frage oder wählen Sie weniger Textstellen aus. |
| „Diese Auswahl ist größer, als die Antwort fassen kann“ | Wählen Sie in der Suche einige Treffer ab. |
| „Diese Antwort wurde nicht fertiggestellt“ | Die Verbindung wurde unterbrochen oder es ist ein Fehler aufgetreten. Stellen Sie die Frage erneut. |
| „Kein Abschnitt enthält alle Suchbegriffe im gewählten Feld“ | Verwenden Sie weniger Suchbegriffe und prüfen Sie die Filter. |
| „Für diese Sammlung existiert noch kein Suchindex“ | Wenden Sie sich an den Support. Fragen im Chat sind weiterhin möglich. |
| „Dienst nicht erreichbar“ | Prüfen Sie Ihre Verbindung und versuchen Sie es später erneut. |

Besteht das Problem weiterhin, wenden Sie sich an den Support. Die
Kontaktmöglichkeit finden Sie auf der Startseite unter **Problem melden**. Zur
Startseite gelangen Sie oben links über **Übersicht**.
