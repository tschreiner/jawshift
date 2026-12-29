# jawshift

[English](README.md) | **Português** | [Deutsch](README.de.md)

Mova os ossos dos maxilares no Blender e veja como o rosto muda.

![O rosto antes, o rosto depois de avançar a mandíbula 10 mm e o movimento em cores](docs/images/before-after.png)

O jawshift é um pacote Python. Você indica a pele e os ossos como objetos comuns do Blender, move um osso, e ele calcula como os tecidos moles acompanham. O resultado é uma shape key no objeto da pele: um controle leva do antes ao depois.

```python
import bpy
from jawshift.blender import Simulation

partes = bpy.data.objects
sim = Simulation(partes["Pele"], [partes["Cranio"], partes["Maxila"], partes["Mandibula"]])

partes["Mandibula"].location.y -= 8    # mova o osso como qualquer objeto
sim.update()                           # o rosto acompanha
```

O primeiro cálculo leva cerca de 5 segundos, os seguintes de 1 a 2 segundos. Para uma análise mais precisa há um segundo método, com elementos finitos, `Simulation(..., method="fem")`, que leva de 10 a 20 segundos. Um terceiro, `"tetra"`, serve como segunda opinião e precisa de mais um pacote. [Qual devo usar? (em inglês)](docs/how-it-works.md#three-methods)

> **Isto é uma simulação, não um produto médico.** Não tome decisões de tratamento com base nela. [Qual é a precisão? (em inglês)](docs/how-it-works.md#how-accurate-is-it)

## Vídeo

[Demonstração, 89 segundos](docs/media/demo-pt.mp4): primeira previsão, antes e depois, cores, corte de um osso, atualização ao vivo, animação, os dois métodos de cálculo.

## Instalar

É preciso ter o Blender 4.2 ou mais novo.

1. Baixe [install_in_blender.py](tools/install_in_blender.py).
2. No Blender, vá ao espaço de trabalho **Scripting**, abra o arquivo e clique em **Run Script** (o triângulo). Leva cerca de um minuto e usa a internet uma vez.

## Experimentar

1. Abra [examples/artificial_head.blend](examples/artificial_head.blend). É uma cabeça feita de formas simples, sem dados de pacientes.
2. O primeiro exemplo já está aberto à esquerda. Clique em **Run Script**.
3. À direita, arraste o controle **Value** da shape key "Predicted face".

Os outros exemplos estão na lista do editor de texto: cortar um osso, comparar planos, animar, atualizar ao vivo e comparar os dois métodos de cálculo.

## Com seus próprios dados

Você precisa de partes 3D prontas do **mesmo** exame: a pele e todos os ossos da imagem, cada um como um objeto. O [guia do Blender (em inglês)](docs/blender.md) explica a preparação, os movimentos, os cortes e as mensagens de erro.

Usa o OrtogOnBlender? Os objetos dele são objetos comuns do Blender e podem ser usados diretamente. O jawshift não depende dele.

## Licença

[MIT](LICENSE)
