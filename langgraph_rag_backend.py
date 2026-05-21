from __future__ import annotations
import os
import tempfile
from typing import Annotated,Any,Dict,Optional,TypedDict
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage,SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph,START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
import requests
import sqlite3
import json

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx    LLM+Embeddings    xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

load_dotenv()
llm=ChatOpenAI(model='gpt-4o-mini')
embeddings=OpenAIEmbeddings(model='text-embedding-3-small')

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx   PDF Retriever    xxxxxxxxxxxxxxxxxxxxxxxxxxxx

_THREAD_RETRIEVERS:Dict[str,Any]={}
_THREAD_METADATA:Dict[str,dict]={}
_THREAD_TITLES: Dict[str, str] = {}
_TITLE_FILE = "thread_titles.json"

def _get_retriever(thread_id:Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None


def ingest_pdf(file_bytes:bytes,thread_id:str,filename:Optional[str]=None)->dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.
    Return a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion")
    with tempfile.NamedTemporaryFile(delete=False,suffix='.pdf')as temp_file:
        temp_file.write(file_bytes)
        temp_path=temp_file.name
    try:
        loader=PyPDFLoader(temp_path)
        docs=loader.load()
        if not docs:
            raise ValueError(
                "PDF contains no readable pages."
            )
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=1000,chunk_overlap=200,separators=["\n\n","\n"," ",""]
        )    
        chunks=splitter.split_documents(docs)
        if not chunks:
            raise ValueError(
                "No readable text found in the PDF."
            )
        vector_store=FAISS.from_documents(
            chunks,
            embeddings
        )
        retriever=vector_store.as_retriever(
            search_type="similarity",search_kwargs={'k':4}
        )
        _THREAD_RETRIEVERS[str(thread_id)]=retriever
        _THREAD_METADATA[str(thread_id)]={
            'filename':filename or os.path.basename(temp_path),
            'documents':len(docs),
            'chunks':len(chunks)
        }
        return{
            'filename':filename or os.path.basename(temp_path),
            'documents':len(docs),
            'chunks':len(chunks)
        }
    finally:
        # the FIASS store keep copies of the text, so the temp file is safe to remove
        try:
            os.remove(temp_path)
        except OSError:
            pass

def load_titles():

    global _THREAD_TITLES

    if os.path.exists(_TITLE_FILE):
        try:

            with open(_TITLE_FILE, "r") as f:

                 _THREAD_TITLES = json.load(f)

        except:

            _THREAD_TITLES = {}

def save_titles():

    with open(_TITLE_FILE, "w") as f:

        json.dump(_THREAD_TITLES, f)

load_titles()

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx   Tools    xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

search_tool=DuckDuckGoSearchRun(region='us-en')

@tool
def calculator(first_num:float,second_num:float,operation:str)->dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add,sub,mul,div
    """
    try:
      if operation=='add':
          result=first_num+second_num
      elif operation=='sub':
          result=first_num-second_num 
      elif operation=='mul':
          result=first_num*second_num 
      elif operation=='div':
          if second_num==0:
              return {'error':'Division by zero is not allowed'}
          
          result=first_num/second_num
      else:
          return {'error':f"Unsupported operation '{operation}' "}
      return{
          'first_num':first_num,
          'second_num':second_num,
          'operation':operation,
          'result':result
      }
    except Exception as e:
        return {'error':str(e)}  



@tool
def rag_tool(query:str,thread_id:Optional[str]=None)->dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """                  
    retriever=_get_retriever(thread_id)
    if retriever is None:
        return {
            'error':"No document indexed for this chat.Upload a PDF first.",
            'query':query
        }
    result=retriever.invoke(query)
    context=[doc.page_content for doc in result]
    metadata=[doc.metadata for doc in result]
    return{
        'query':query,
        'context':context,
        'metadata':metadata,
        'source_file':_THREAD_METADATA.get(str(thread_id),{}).get('filename')
    }

@tool
def get_weather_data(city:str)->str:
    """
    This function fetches the current weather data for a given city
    """
    url=f'http://api.weatherstack.com/current?access_key=ca053ecb2004a6b53dbd8ffeb6&query={city}'
    response=requests.get(url)
    return response.json()
tools=[search_tool,calculator,rag_tool,get_weather_data]
llm_with_tools=llm.bind_tools(tools)

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx       State         xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]


#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx      Nodes          xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

def chat_node(state:ChatState,config=None):
    """LLM node that may answer or request a tool call."""
    thread_id=None
    if config and isinstance(config,dict):
        thread_id=config.get("configurable",{}).get('thread_id')
    system_message=SystemMessage(
        content=(
            f"""You are a helpful assistant. For questions about the uploaded PDF ,
            call  the 'rag-tool' and include the thread_id '{thread_id}'.
            You can also use the web search, stock price and claculator tools when needed.
            If no document is available, ask the user to upload a pdf
            """
        )
    )    
    messages=[system_message,*state['messages']]
    response=llm_with_tools.invoke(messages,config=config)
    return {'messages':[response]}
tool_node=ToolNode(tools)


#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx     Checkpointer     xxxxxxxxxxxxxxxxxxxxxxxxxxxxx

conn=sqlite3.connect(database='Chatbot.db',check_same_thread=False)
checkpointer=SqliteSaver(conn)

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx  Graph     xxxxxxxxxxxxxxxxxxxxxxxxxxxx
graph=StateGraph(ChatState)
graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')

chatbot=graph.compile(checkpointer=checkpointer)


#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx     Helper    xxxxxxxxxxxxxxxxxxxxxxxxx

def retrieve_all_threads():

    threads = []

    seen = set()

    try:

        for checkpoint in checkpointer.list(None):

            thread_id = str(
                checkpoint.config['configurable']['thread_id']
            )

            if thread_id in seen:
                continue

            seen.add(thread_id)

            title = _THREAD_TITLES.get(
                thread_id,
                f"Chat {thread_id[:8]}"
            )

            threads.append({
                "thread_id": thread_id,
                "title": title
            })

    except Exception as e:

        print("Thread retrieval error:", e)

    return threads


def thread_has_documents(thread_id:str)->bool:
    return str(thread_id) in _THREAD_RETRIEVERS

def delete_thread(thread_id: str):

    global conn

    cursor = conn.cursor()

    try:

        # Delete checkpoints
        try:

            cursor.execute(
                """
                DELETE FROM checkpoints
                WHERE thread_id = ?
                """,
                (str(thread_id),)
            )

        except Exception as e:

            print("Checkpoint delete error:", e)

        # Delete writes
        try:

            cursor.execute(
                """
                DELETE FROM writes
                WHERE thread_id = ?
                """,
                (str(thread_id),)
            )

        except Exception as e:

            print("Writes delete error:", e)

        conn.commit()

    except Exception as e:

        print("DELETE ERROR:", e)

    # Remove memory cache
    _THREAD_RETRIEVERS.pop(str(thread_id), None)

    _THREAD_METADATA.pop(str(thread_id), None)

    _THREAD_TITLES.pop(str(thread_id), None)

    save_titles()


def thread_document_metadata(thread_id:str)->dict:
    return _THREAD_METADATA.get(str(thread_id),{})

def set_thread_title(thread_id: str, title: str):

    _THREAD_TITLES[str(thread_id)] = title

    save_titles()