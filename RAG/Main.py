"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   XAT RAG - REDUCCIÓ DE DANYS                               ║
║                                                                              ║
║  Aplicació RAG (Retrieval-Augmented Generation) per consultar documentació  ║
║  sobre reducció de danys, salut mental i recursos comunitaris.             ║
║                                                                              ║
║  ARQUITECTURA:                                                              ║
║  ┌─────────────┐  ┌──────────────┐  ┌──────────┐  ┌──────────────┐         ║
║  │ Knowledge   │→ │ Chunking     │→ │Embedding │→ │    ChromaDB  │         ║
║  │   Base      │  │ (LangChain)  │  │(HuggingF)│  │  (Vector DB) │         ║
║  └─────────────┘  └──────────────┘  └──────────┘  └──────────────┘         ║
║                                                                              ║
║  ┌────────────┐   ┌──────────────┐  ┌────────────┐  ┌──────────────┐       ║
║  │  Pregunta  │→ │  Recuperació │→ │   Prompt   │→ │   Ollama     │→Answer║
║  │            │  │  Semàntica   │  │  (Context) │  │  (LLM)       │       ║
║  └────────────┘  └──────────────┘  └────────────┘  └──────────────┘       ║
║                                                                              ║
║  DEPENDÈNCIES: langchain, chromadb, ollama, gradio, huggingface             ║
║  PYTHON: 3.11+                                                              ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import gradio as gr
import chromadb as ch
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM


# ============================================================================
# CONSTANTS
# ============================================================================

# Model d'Ollama per generar respostes
# REQUERIMENT: Executa `ollama pull llama3.2` primer
MODEL = "llama3.2"

# Directori persistent per emmagatzemar la base de dades vectorial
DB_NAME = "aixo_es_una_maleïda_base_de_dades"

# Variable global per reutilitzar el vectorstore durant tota la sessió
# Evita recarregar documents en cada consulta
vectorstore: Chroma | None = None


# ============================================================================
# PART 2: CÀRREGA I INDEXACIÓ (Una sola vegada per sessió)
# ============================================================================

def configuracio_inicial():
    """
    Executa una sola vegada per inicialitzar la base de dades vectorial.
    
    PROCÉS:
    1. Carrega tots els fitxers .md de knowledge-base/
    2. Divideix els documents en chunks (fragments de mida raonable)
    3. Genera embeddings (vectoritzar cada chunk)
    4. Guarda vectors i metadades a ChromaDB (persistent)
    
    La primera vegada crea la col·lecció.
    Quan existeix, reutilitza sense reindexar (evita duplicats).
    
    RAISES:
        ValueError: Si no es carreguen documents de knowledge-base/
        
    GLOBALS MODIFICADES:
        vectorstore: Seta a la col·lecció ChromaDB
    """
    
    global vectorstore
    print("Configuració inicial del sistema")
    # Ruta LOCAL: la carpeta knowledge-base ha d'estar al mateix directori que aquest script
    KNOWLEDGE_BASE_PATH = r"knowledge-base"

    text_loader_kwargs = {'encoding': 'utf-8'}

    # ─────────────────────────────────────────────────────────────────────
    # PAS 1: CARREGA DE DOCUMENTS (DirectoryLoader LangChain)
    # ─────────────────────────────────────────────────────────────────────
    # Llegeix recursivament tots els fitxers .md de knowledge-base/
    # glob="**/*.md" busca en subdirectories (si les hi ha)
    loader = DirectoryLoader(
        KNOWLEDGE_BASE_PATH,
        glob="**/*.md",
        loader_cls=TextLoader,  # Carregador de text simple
        loader_kwargs=text_loader_kwargs
    )
    documents = loader.load()
    
    if not documents:
        raise ValueError(f"No s'han carregat documents .md des de {KNOWLEDGE_BASE_PATH}")

    print(f"Documents carregats: {len(documents)}")

    # ─────────────────────────────────────────────────────────────────────
    # PAS 2: CHUNKING (Divisió en fragments)
    # ─────────────────────────────────────────────────────────────────────
    # Divideix cada document en chunks de mida raonable
    # chunk_size=1250: cada fragment ~1250 caràcters
    # chunk_overlap=200: solapament per mantenir context (200 chars)
    text_splitter = CharacterTextSplitter(chunk_size=1250, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Chunks creats: {len(chunks)}")

    # ─────────────────────────────────────────────────────────────────────
    # PAS 3: EMBEDDINGS (Vectorització)
    # ─────────────────────────────────────────────────────────────────────
    # Converteix text a vectors numèrics (768 dimensions)
    # Model: sentence-transformers (multilingüe, suporta català)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    # ─────────────────────────────────────────────────────────────────────
    # PAS 4: PERSISTENT STORAGE (ChromaDB)
    # ─────────────────────────────────────────────────────────────────────
    # Crea/reutilitza una base de dades vectorial persistent
    # get_or_create_collection: NO esborrem, REUTILITZEM col·leccions existents
    client = ch.PersistentClient(path=DB_NAME)
    collection = client.get_or_create_collection(name="kb_chunks")

    # Connecta Chroma amb el client persistent
    vectorstore = Chroma(
        client=client,
        collection_name="kb_chunks",
        embedding_function=embeddings,
    )

    # ─────────────────────────────────────────────────────────────────────
    # GESTIÓ DE DUPLICATS
    # ─────────────────────────────────────────────────────────────────────
    # collection.count() retorn el nombre de chunks indexats
    # Si és 0 (primera vegada), afegim tots els chunks
    # Si ja té chunks, es reutilitza sense reindexar
    if collection.count() == 0:
        vectorstore.add_documents(documents=chunks)
        print(f"✅ Vectorstore creat amb {collection.count()} fragments\n")
    else:
        print(f"✅ Col·lecció existent reutilitzada amb {collection.count()} fragments\n")


# ============================================================================
# PART 3: FUNCIÓ RAG (Pipeline de consulta)
# ============================================================================

def rag_chat(message: str, chat_history: list, num_results: int = 3):
    """
    Pipeline RAG COMPLET: recupera documents rellevants i genera resposta.
    
    FLOW:
    1. Embedding de la pregunta (mateixa funció que a Part 2)
    2. Similitud semàntica: cerca N chunks més rellevants a ChromaDB
    3. Construcció de prompt amb fragments + pregunta
    4. Generació amb Ollama LLM
    5. Retorn de resposta + actualització historial
    
    ARGUMENTS:
        message (str): La pregunta de l'usuari
        chat_history (list): Historial anterior de la conversa
        num_results (int): Nombre de fragments recuperats (defecte: 3)
    
    RETORNA:
        tuple: (resposta_text, chat_history_actualitzat)
    
    RAISES:
        Retorna missatge d'error si vectorstore no està inicialitzat
    """
    
    global vectorstore
    
    # Validació inicial
    if vectorstore is None:
        return "Error: Vectorstore no inicialitzat. Executa configuracio_inicial() primer.", chat_history
    
    # ─────────────────────────────────────────────────────────────────────
    # PAS 1: LLM LOCAL VIA OLLAMA
    # ─────────────────────────────────────────────────────────────────────
    # Crea instància del model d'Ollama
    # REQUERIMENT: ollama serve ha d'estar executant-se
    llm = OllamaLLM(model=MODEL)

    # ─────────────────────────────────────────────────────────────────────
    # PAS 2: MEMÒRIA DE CONVERSA
    # ─────────────────────────────────────────────────────────────────────
    # Manté context de preguntes/respostes anteriors
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    # ─────────────────────────────────────────────────────────────────────
    # PAS 3: RETRIEVER (Recuperació Semàntica)
    # ─────────────────────────────────────────────────────────────────────
    # search_kwargs={"k": num_results}: recupera N chunks semblants
    # Usa similitud per embedding (cosinus)
    retriever = vectorstore.as_retriever(search_kwargs={"k": num_results})

    # ─────────────────────────────────────────────────────────────────────
    # PAS 4: CADENA CONVERSACIONAL RAG
    # ─────────────────────────────────────────────────────────────────────
    # ConversationalRetrievalChain combina:
    # - Retriever (busca documents)
    # - LLM (genera resposta)
    # - Memory (manté context)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm, 
        retriever=retriever, 
        memory=memory
    )
    print(f"Pipeline RAG creat correctament! (Recuperant {num_results} fragments)")

    # ─────────────────────────────────────────────────────────────────────
    # PAS 5: GENERAR RESPOSTA
    # ─────────────────────────────────────────────────────────────────────
    # Passa la pregunta, i la cadena fa tot el treball
    response = conversation_chain({"question": message})
    
    # ─────────────────────────────────────────────────────────────────────
    # PAS 6: EXTREURE I RETORNAR RESPOSTA
    # ─────────────────────────────────────────────────────────────────────
    # response és un dict. Saquem la clau "answer"
    answer = response.get("answer", "No s'ha pogut generar resposta")
    
    # Retorna resposta i historial actualitzat
    return answer, chat_history + [(message, answer)]



# ============================================================================
# PART 4: INTERFÍCIE GRADIO
# ============================================================================

if __name__ == "__main__":
    # ─────────────────────────────────────────────────────────────────────
    # INICIALITZACIÓ
    # ─────────────────────────────────────────────────────────────────────
    # Executa una vegada: carrega documents i indexa ChromaDB
    configuracio_inicial()
    print("Sistema inicialitzat correctament! Ara podeu interactuar amb el chatbot.")
    
    # ─────────────────────────────────────────────────────────────────────
    # INTERFÍCIE GRADIO
    # ─────────────────────────────────────────────────────────────────────
    with gr.Blocks(title="Xat RAG - Reducció de Danys", theme=gr.themes.Soft()) as demo:
        # TÍTOL I DESCRIPCIÓ
        gr.Markdown("# 🌿 Xat RAG - Reducció de Danys")
        gr.Markdown("Benvingut a l'aplicació de Reducció de Danys amb RAG!")
        gr.Markdown("Aquesta eina integra una base de coneixement local amb Intel·ligència Artificial per proporcionar respostes precises.")
        
        # COMPONENTA DE XAT
        # Mostra historial de preguntes/respostes
        chatbot = gr.Chatbot(label="Conversa", bubble_full_width=False, height=400)
        
        # FILA 1: ENTRADA DE TEXT
        with gr.Row():
            msg = gr.Textbox(
                label="Escriu la teva pregunta",
                placeholder="Ex: Quins són els riscos del consum?",
                lines=2
            )
        
        # FILA 2: SLIDER DINÀMIC
        # Permet controlar quants documents es recuperen (1-5)
        with gr.Row():
            num_results_slider = gr.Slider(
                minimum=1, maximum=5, value=3, step=1,
                label="Fragments recuperats"
            )
        
        # FILA 3: BOTONS
        with gr.Row():
            clear_btn = gr.Button("Esborrar historial", variant="stop")
            submit_btn = gr.Button("Enviar", variant="primary")

        # ─────────────────────────────────────────────────────────────────
        # FUNCIÓ CALLBACK: respond
        # ─────────────────────────────────────────────────────────────────
        def respond(message, chat_history, num_fragments):
            """
            Callback executa quan l'usuari envia una pregunta.
            
            ARGUMENTS:
                message: Text que l'usuari va escriure
                chat_history: Historial acumulat de la conversa
                num_fragments: Valor del slider (nombre de fragments)
                
            RETORNA:
                ("", updated_history): Text buit (netejar input) i historial actualitzat
            """
            answer, updated_history = rag_chat(message, chat_history, num_results=num_fragments)
            return "", updated_history

        # ─────────────────────────────────────────────────────────────────
        # EVENT BINDINGS
        # ─────────────────────────────────────────────────────────────────
        # Quan l'usuari pressiona Enter al textbox
        msg.submit(respond, [msg, chatbot, num_results_slider], [msg, chatbot])
        
        # Quan l'usuari fa clic al botó "Enviar"
        submit_btn.click(respond, [msg, chatbot, num_results_slider], [msg, chatbot])
        
        # Quan l'usuari fa clic al botó "Esborrar historial"
        clear_btn.click(lambda: None, None, chatbot)
    
    # ─────────────────────────────────────────────────────────────────────
    # LAUNCH
    # ─────────────────────────────────────────────────────────────────────
    # Inicia el servidor web de Gradio
    # http://127.0.0.1:7860
    demo.launch()