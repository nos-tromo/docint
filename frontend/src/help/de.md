## Wofür ist docint?

Mit docint durchsuchen und befragen Sie Ihre eigenen Dokumente. Sie laden
Dateien in eine Sammlung und stellen Fragen dazu. Ein KI-Modell antwortet und
nennt die Stellen, auf die es sich stützt. Außerdem wertet docint die Dokumente
aus, zum Beispiel nach Namen und Themen. Was Sie davon brauchen, stellen Sie in
einem Bericht zusammen.

## Erste Schritte

1. Öffnen Sie links **Datenimport**.
2. Geben Sie unter **Sammlung** einen Namen ein. docint legt die Sammlung an.
3. Ziehen Sie Ihre Dateien in das Feld darunter und klicken Sie auf
   **Importieren**.
4. Warten Sie, bis der Import abgeschlossen ist. docint wählt die Sammlung dann
   aus.
5. Öffnen Sie **Chat** und stellen Sie Ihre erste Frage.

## Die Sammlung

Links oben steht die Sammlung, in der Sie gerade arbeiten. Klicken Sie auf den
Namen, um zu einer anderen zu wechseln. Dokumente, Chats, Auswertungen und
Berichte gehören immer zu einer Sammlung. Sie sehen nur die der gewählten.

- Legen Sie für jeden Vorgang eine eigene Sammlung an. Dann stammen die
  Antworten nur aus den Dokumenten, die dazugehören.
- Beim Wechsel schließt docint den offenen Chat. Sie finden ihn unter
  **Sessions** wieder, wenn Sie zurückwechseln.
- Um die Sammlung zu löschen, zeigen Sie auf ihren Namen und klicken auf den
  Papierkorb. Damit löschen Sie auch ihre Dokumente, Chats und Berichte. Das
  lässt sich nicht rückgängig machen. Einzelne Dokumente können Sie nicht
  löschen.

## Dateien importieren

1. Öffnen Sie **Datenimport** und geben Sie unter **Sammlung** einen neuen Namen
   ein. Wählen Sie eine vorhandene Sammlung, kommen die Dateien dort hinzu.
2. Ziehen Sie Dateien oder einen Ordner in das Feld oder klicken Sie darauf.
3. Wählen Sie, was docint zusätzlich erstellen soll. Ein Klick schaltet eine
   Auswertung ein oder aus:
   - **Entitäten** findet Namen, zum Beispiel von Personen und Orten.
   - **Hatespeech** markiert Stellen, die Hassrede sein könnten.
   - **Zusammenfassung** fasst die Sammlung zusammen. Das dauert am längsten.
   - **Themen** ordnet die Textstellen nach Themen. Die Auswahl erscheint nur,
     wenn sie bei Ihnen eingerichtet ist.
4. Klicken Sie auf **Importieren**.

docint liest PDF- und Word-Dateien (`.docx`), Textdateien, Tabellen und Bilder.
Audio und Video wandelt es in Text um, wenn das bei Ihnen eingerichtet ist.
Andere Dateitypen überspringt es.

### Während des Imports

- Solange die Dateien hochladen, darf der Tab nicht neu geladen oder geschlossen
  werden. Bricht das Hochladen ab, wählen Sie dieselben Dateien noch einmal aus.
  Was schon angekommen ist, wird nicht erneut gesendet.
- Danach arbeitet der Server allein weiter. Sie können die Seite verlassen. Den
  Stand sehen Sie unter **Importläufe**.
- Mit **Abbrechen** beenden Sie einen Import. Dateien, die schon fertig sind,
  bleiben in der Sammlung.
- Dateien, die schon in der Sammlung sind, überspringt docint. **Entitäten** und
  **Hatespeech** können Sie für sie nicht nachholen. Eine **Zusammenfassung**
  und **Themen** erstellen Sie später unter **Analyse**.

## Dokumente ansehen

**Dokumente** zeigt alle Dateien der Sammlung. Zeigen Sie auf eine Zeile, dann
erscheinen zwei Symbole:

- **Dokument-Vorschau** öffnet die Datei.
- **Diese Quelle als Auszug herunterladen (ZIP)** lädt ihren Inhalt als Text
  herunter.

Unter **Datenauszüge** erstellen Sie mit **Auszug erstellen** den Text der ganzen
Sammlung: Dokumenttexte, Transkripte und Bildbeschreibungen. Das läuft weiter,
wenn Sie die Seite verlassen. Den fertigen Auszug laden Sie mit **Auszug
herunterladen (ZIP)** herunter.

Ist ein Chat geöffnet, laden Sie rechts oben mit **Session-Quellen herunterladen
(ZIP)** die Dateien herunter, die er als Quellen nennt.

## Fragen stellen

Schreiben Sie unter **Chat** Ihre Frage in das Feld unten und klicken Sie auf
**Senden** oder drücken Sie die Eingabetaste. Mit Umschalt- und Eingabetaste
beginnen Sie eine neue Zeile. Sie können nachfragen: docint kennt den bisherigen
Chat.

**Neuer Chat** beginnt von vorn. Frühere Chats stehen links unter **Sessions**.
Zeigen Sie auf einen Chat, um ihn mit dem Papierkorb zu löschen.

### Die Antwort prüfen

- Die hochgestellten Zahlen im Text verweisen auf die **Quellen** unter der
  Antwort. Klicken Sie auf eine Quelle, sehen Sie die Textstelle. Mit
  **Dokument-Vorschau** öffnen Sie die Datei.
- Ist die Textstelle in einer anderen Sprache, zeigen Sie darauf und klicken auf
  **Übersetzen**.
- docint vergleicht die Antwort mit den Quellen und zeigt das Ergebnis darunter:
  ein grüner Haken, wenn sie zusammenpassen, ein rotes Kreuz bei einer möglichen
  Abweichung. Klicken Sie auf die Zeile, um mehr zu erfahren. Bei
  „Antwortvalidierung nicht verfügbar“ hat docint nicht verglichen.
- Fragen Sie nach einer Bewertung, gibt das Modell auch eine eigene Einschätzung.
  Sie ist im Text gekennzeichnet und wird nicht gegen die Quellen geprüft.

Mit **Antwort kopieren** kopieren Sie den Text. **Herunterladen** über dem Chat
speichert den ganzen Chat als Textdatei.

### Festlegen, woraus docint antwortet

Rechts über dem Chat stehen mehrere Symbole. Zeigen Sie auf ein Symbol, um zu
sehen, was es tut und wie es eingestellt ist.

- **Antworten aus** wechselt mit jedem Klick zwischen **Allem**, **Dokumenten**
  und **Bildern**.
- Das Symbol daneben legt fest, ob docint Ihre früheren Fragen berücksichtigt.
  Bei **Nur aktuellste Nachricht (stateless)** tut es das nicht, und die Antwort
  wird nicht im Chat gespeichert.
- **Filter** schränkt die Quellen ein, zum Beispiel nach Datum. Setzen Sie zuerst
  das Häkchen bei **Metadatenfilter aktivieren**. Die Filter gelten auch für neue
  Chats, bis Sie das Häkchen entfernen.

Das Gehirn neben **Senden** schaltet **Reasoning** ein. Das Modell denkt dann
nach, bevor es antwortet. Das dauert länger.

### Stellen suchen und auswählen

Rechts neben dem Chat suchen Sie nach Wörtern. Ist die Suche geschlossen, öffnen
Sie sie mit **Suchbereich einblenden**. docint zeigt Textstellen, die alle Wörter
enthalten. Unter **Suchen in** wählen Sie statt **Text** auch **Autor**,
**Netzwerk** oder **UUID**.

Klicken Sie auf einen oder mehrere Treffer, antwortet docint nur noch aus diesen
Stellen. Wie viele es sind, steht über dem Chat. Das Kreuz daneben hebt die
Auswahl auf.

### Viele Fragen auf einmal

1. Schreiben Sie die Fragen in eine Textdatei (`.txt`), eine Frage pro Zeile.
2. Klicken Sie auf die Büroklammer neben dem Eingabefeld und wählen Sie die Datei.
3. Prüfen Sie die Angaben und klicken Sie auf **Fragen ausführen**.

docint beantwortet jede Frage für sich und schreibt alle Antworten in einen neuen
Chat. Sie können die Seite währenddessen schließen.

## Auswertungen ansehen

Unter **Analyse** finden Sie:

- **Entitäten**: Wählen Sie eine **Entitätskategorie** und eine **Entität**. docint
  zeigt alle Stellen, an denen sie vorkommt. **Graph** zeigt, welche Entitäten
  miteinander verbunden sind.
- **Hatespeech**: die markierten Stellen mit Kategorie und Begründung.
- **Zusammenfassung**: Mit **Erstellen** oder **Aktualisieren** lassen Sie sie neu
  schreiben. Das kann einige Minuten dauern.
- **Themen**: worum es in der Sammlung geht. **Im Chat fragen** öffnet einen
  neuen Chat, der nur dieses Thema berücksichtigt.

Über den Funden bei **Entitäten** und **Hatespeech** stehen **Alle Funde
übersetzen**, **Alle Funde zum Bericht hinzufügen** und **CSV exportieren**. Sie
gelten für alle Funde, auch für solche, die noch nicht angezeigt werden.

## Einen Bericht zusammenstellen

1. Klicken Sie bei einer Antwort, einem Fund, der Zusammenfassung oder den Themen
   auf **Zu Bericht hinzufügen**. Der Eintrag kommt in den Bericht, den Sie unter
   **Bericht** ausgewählt haben. Ist keiner ausgewählt, legt docint einen neuen
   an.
2. Öffnen Sie **Bericht** und ergänzen Sie **Titel**, **Bearbeiter/-in** und
   **Aktenzeichen**.
3. Ordnen Sie die Einträge mit den Pfeilen und schreiben Sie Notizen dazu.
4. Klicken Sie auf **Herunterladen** und wählen Sie ein Format. Ein **PDF**
   entsteht im Hintergrund und lädt herunter, sobald es fertig ist.

Der Bericht hält jeden Eintrag so fest, wie er beim Hinzufügen war. Ein Symbol
mit Haken zeigt, dass etwas schon **Im Bericht** ist. Klicken Sie noch einmal
darauf, entfernen Sie es wieder. Einen ganzen Chat fügen Sie über dem Chat mit
**Ganzen Chat zum Bericht hinzufügen** hinzu.

## Überblick und automatische Löschung

Das **Dashboard** zeigt die häufigsten Entitäten und die letzten Chats der
Sammlung.

Steht dort **Automatische Löschung**, löscht docint Dokumente eine feste Zeit nach
dem Import. Chats, Berichte und Auszüge, die darauf beruhen, gehen mit. Was
demnächst gelöscht wird, ist dort mit Datum aufgeführt. Verlängern können Sie die
Frist nicht. Laden Sie vorher herunter, was Sie behalten müssen.

## Den Zweck angeben

Oben in der Kopfzeile geben Sie an, wofür Sie die App benutzen:

1. Klicken Sie auf **Kein Zweck angegeben** oder **Zweck erforderlich**.
2. Tragen Sie ein **Aktenzeichen**, eine **Begründung** oder beides ein.
3. Klicken Sie auf **Speichern**.

Der Zweck gilt für alles, was Sie danach in docint tun, und wird mit protokolliert.
Ändern Sie ihn, wenn Sie an etwas anderem weiterarbeiten. Steht dort **Zweck
erforderlich**, fragt docint vor manchen Aktionen danach.

## Gut zu wissen

- Prüfen Sie wichtige Aussagen an den Quellen. Das KI-Modell kann Fehler machen
  oder etwas übersehen. Findet docint nichts, heißt das nicht, dass in den
  Dokumenten nichts dazu steht.
- Auch **Entitäten**, **Hatespeech** und **Themen** erkennt ein Modell. Es
  markiert manches zu Unrecht und übersieht anderes.
- Andere Benutzer sehen Ihre Sammlungen, Chats und Berichte nicht. Administratoren
  können darauf zugreifen. Das wird protokolliert.
- Übersetzungen speichert docint nicht. Im Bericht bleiben sie, wenn Sie die
  Stelle erst übersetzen und dann hinzufügen.

## Wenn etwas nicht klappt

| Was Sie sehen | Was Sie tun können |
|---|---|
| **Importieren** lässt sich nicht anklicken | Geben Sie eine **Sammlung** an und wählen Sie mindestens eine Datei aus. |
| **Fehlgeschlagen** bei einem Import | Importieren Sie die Dateien noch einmal. Was schon fertig ist, überspringt docint. |
| Eine Datei fehlt unter **Dokumente** | docint kann den Dateityp nicht lesen oder hat in der Datei nichts gefunden. Speichern Sie sie zum Beispiel als PDF und importieren Sie sie noch einmal. |
| „Live-Aktualisierung getrennt“ | Der Import läuft weiter. Klicken Sie auf **Neu verbinden**. |
| „Wählen Sie eine Sammlung aus, bevor Sie einen Chat starten“ | Wählen Sie links oben eine Sammlung. |
| „Die Anfrage ist zu groß für das Modell“ | Stellen Sie eine kürzere Frage oder wählen Sie weniger Stellen aus. |
| „Diese Auswahl ist größer, als die Antwort fassen kann“ | Wählen Sie in der Suche einige Treffer ab. |
| „Diese Antwort wurde nicht fertiggestellt“ | Die Verbindung brach ab, oder ein Fehler trat auf. Stellen Sie die Frage noch einmal. |
| „Kein Abschnitt enthält alle Suchbegriffe im gewählten Feld“ | Suchen Sie nach weniger Wörtern und prüfen Sie die Filter. |
| „Für diese Sammlung existiert noch kein Suchindex“ | Wenden Sie sich an den Support. Fragen im Chat funktionieren trotzdem. |
| „Dienst nicht erreichbar“ | Prüfen Sie Ihre Verbindung und versuchen Sie es später noch einmal. |

Kommen Sie nicht weiter, wenden Sie sich an den Support. Den Kontakt finden Sie
auf der Startseite unter **Problem melden**. Zur Startseite kommen Sie oben
links über **Übersicht**.
