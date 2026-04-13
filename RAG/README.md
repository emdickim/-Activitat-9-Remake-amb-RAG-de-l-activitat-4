# 🌿 Xat RAG - Reducció de Danys

Aplicació web interactiva que combina Intel·ligència Artificial local amb una base de coneixement especialitzada en **Reducció de Danys**, **Salut Mental** i **Recursos Comunitaris**.

---

## 📋 Taula de Continguts

- [Descripció](#descripció)
- [Base de Coneixement](#base-de-coneixement)
- [Pipeline RAG](#pipeline-rag)
- [Instal·lació](#instal·lació)
- [Ollama](#ollama)
- [Execució](#execució)
- [Interfície](#interfície)
- [Tecnologies](#tecnologies)

---

## 📖 Descripció

**Objectiu:** Desenvolupar una aplicació RAG que permet als usuaris fer preguntes sobre reducció de danys i rebre respostes basades en documents locals.

**Àmbit:** L'aplicació cobreix 5+ categories:
- FAQs sobre reducció de danys
- Neurociència i efectes de les drogues
- Salut mental i consum
- Recursos comunitaris a Catalunya
- Context històric i polítiques
- Aliments i receptes responsables

**Cas d'Ús:** Persones que busquen informació, professionals, estudiants.

---

## 📂 Base de Coneixement

```
knowledge-base/
├── faqs_reduccio_danys.md
├── historia_context_RD.md
├── historia_cultural_drogues.md
├── neurociencia_cervell_drogues.md
├── salut_mental_consum.md
├── legalitzacio_politiques_globals.md
├── recursos_locals_catalonia.md
├── comunitat_familia.md
├── alternatives_naturals_benestar.md
└── receptes_canabiques.md
```

Total: **10 fitxers Markdown** amb contingut de qualitat.

---

## 🔄 Pipeline RAG

### Fase 1: Inicialització (Una vegada)

```
Carrega de Fitxers (DirectoryLoader)
        ↓
Divisió en Chunks (1250 chars, 200 overlap)
        ↓
Embedding/Vectorització (HuggingFace)
        ↓
Indexació ChromaDB (Persistent, get_or_create_collection)
```

### Fase 2: Per cada pregunta

```
Embedding de la pregunta
        ↓
Recuperació semàntica (similarity_search, N=3 per defecte)
        ↓
Construcció del context
        ↓
Generació amb Ollama (llama3.2)
        ↓
Retorn de resposta a Gradio
```

**Avantatges:**
- ✅ Respostes ancorades a documents
- ✅ Sense al·lucinacions
- ✅ Privacitat total
- ✅ Actualitzable fàcilment

---

## 💻 Instal·lació

### Prerequisits

- Python 3.11 o 3.12
- Git
- Ollama

### Passos

```bash
# 1. Clonar
git clone https://github.com/[TU_USUARI]/RAG.git
cd RAG

# 2. Entorn virtual
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows

# 3. Dependències
python -m pip install langchain langchain-core langchain-community \
    langchain-huggingface langchain-chroma langchain-ollama gradio \
    chromadb sentence-transformers numpy

# 4. Verificar
python -c "import gradio; import langchain; print('✅ OK')"
```

---

## 🚀 Ollama

### Instal·lació

Descàrrega des de [ollama.com](https://ollama.com)

### Engegar

```bash
# Terminal 1
ollama serve

# Terminal 2 (primera vegada)
ollama pull llama3.2

# Verificar
ollama list
```

### Docker (opcional)

```bash
docker run -d -p 11434:11434 -v ollama:/root/.ollama ollama/ollama
docker exec ollama ollama pull llama3.2
```

---

## ▶️ Execució

```bash
# Activar entorn
.venv\Scripts\Activate.ps1

# Executar
python Main.py

# Obrir navegador a http://127.0.0.1:7860
```

---

## 🎮 Interfície

### Components
- **Títol:** Xat RAG - Reducció de Danys
- **Chat:** Historial interactiu
- **Input:** Camp per a preguntes
- **Slider:** Fragments (1-5, default 3)
- **Botons:** Enviar, Esborrar historial

### Exemple
```
Pregunta: "Quins són els riscos del consum?"
Resposta: (Basada en neurociencia_cervell_drogues.md + salut_mental_consum.md)
```

---
![alt text](image.png)
## 🛠️ Tecnologies

| Component | Tecnologia |
|-----------|-----------|
| LLM | Ollama (llama3.2) |
| Embeddings | HuggingFace |
| Vector DB | ChromaDB |
| Framework | LangChain |
| Interfície | Gradio |
| Lenguatge | Python 3.11/3.12 |

---

## 🔒 Privacitat

✅ Models locals (sense dades externes)
✅ ChromaDB persistent (sense cloud)
✅ Open source i auditable

---

## 🐛 Troubleshooting

```
"No module named 'langchain'"
→ python -m pip install langchain

"Connection refused" (Ollama)
→ ollama serve

"ModuleNotFoundError: UnstructuredMarkdownLoader"
→ Ja arreglat, usa TextLoader
```

---

## 📚 Referencies

- [LangChain](https://python.langchain.com)
- [Gradio](https://gradio.app)
- [ChromaDB](https://docs.trychroma.com)
- [Ollama](https://ollama.ai)

---

**Versió:** 1.0 | **Data:** Abril 2026