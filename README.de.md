# jawshift

[English](README.md) | [Português](README.pt.md) | **Deutsch**

Kieferknochen in Blender verschieben und sehen, wie sich das Gesicht verändert.

![Das Gesicht vorher, nachher mit 10 mm vorverlagertem Unterkiefer und die Bewegung als Farben](docs/images/before-after.png)

jawshift ist ein Python-Paket. Du gibst Haut und Knochen als normale Blender-Objekte an, verschiebst einen Knochen, und es berechnet, wie die Weichteile folgen. Das Ergebnis ist ein Shape Key auf dem Hautobjekt: Ein Regler führt von vorher zu nachher.

```python
import bpy
from jawshift.blender import Simulation

teile = bpy.data.objects
sim = Simulation(teile["Haut"], [teile["Schädel"], teile["Oberkiefer"], teile["Unterkiefer"]])

teile["Unterkiefer"].location.y -= 8    # Knochen wie jedes andere Objekt bewegen
sim.update()                            # das Gesicht folgt
```

Die erste Berechnung dauert etwa 5 Sekunden, jede weitere Planung 1 bis 2 Sekunden. Für den genaueren Blick gibt es eine zweite Methode mit finiten Elementen, `Simulation(..., method="fem")`, sie braucht 10 bis 20 Sekunden. Eine dritte, `"tetra"`, liefert eine zweite Meinung und braucht ein weiteres Paket. [Welche soll ich nehmen? (Englisch)](docs/how-it-works.md#three-methods)

> **Das ist eine Simulation, kein Medizinprodukt.** Triff damit keine Behandlungsentscheidungen. [Wie genau ist das? (Englisch)](docs/how-it-works.md#how-accurate-is-it)

## Video

[Vorführung auf Englisch, 89 Sekunden](docs/media/demo-en.mp4): erste Vorhersage, vorher und nachher, Farben, Knochen schneiden, Live-Aktualisierung, Animation, beide Rechenmethoden.

## Installieren

Du brauchst Blender 4.2 oder neuer.

1. Lade [install_in_blender.py](tools/install_in_blender.py) herunter.
2. Wechsle in Blender in den Arbeitsbereich **Scripting**, öffne die Datei und drücke **Run Script** (das Dreieck). Das dauert etwa eine Minute und braucht einmal Internet.

## Ausprobieren

1. Öffne [examples/artificial_head.blend](examples/artificial_head.blend). Darin ist ein Kopf aus einfachen Formen, keine Patientendaten.
2. Links ist schon das erste Beispiel offen. Drücke **Run Script**.
3. Ziehe rechts am Regler **Value** des Shape Keys „Predicted face“.

Die übrigen Beispiele findest du in der Auswahlliste des Texteditors: Knochen schneiden, Planungen vergleichen, animieren, live aktualisieren, beide Rechenmethoden vergleichen.

## Mit eigenen Daten

Du brauchst fertige 3D-Teile aus **einem** Scan: die Haut und alle Knochen im Bild, jedes Teil als eigenes Objekt. Der [Blender-Leitfaden (Englisch)](docs/blender.md) erklärt Vorbereitung, Bewegen, Schneiden und die Fehlermeldungen.

Du arbeitest mit OrtogOnBlender? Dessen Objekte sind normale Blender-Objekte, du kannst sie direkt übergeben. jawshift hängt nicht davon ab.

## Lizenz

[MIT](LICENSE)
