import os
import json
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Literal
import warnings
warnings.filterwarnings('ignore')
from pydantic import BaseModel, Field
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
import time
from langchain_gigachat import GigaChat
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
import concurrent.futures

class Question(BaseModel):
    text: str
    kind: Literal["number", "name", "boolean", "names"]

class SourceReference(BaseModel):
    pdf_sha1: str = Field(..., description="SHA1 hash of the PDF file")
    page_index: int = Field(..., description="Zero-based physical page number in the PDF file")

class Answer(BaseModel):
    question_text: Optional[str] = Field(None, description="Text of the question")
    kind: Optional[Literal["number", "name", "boolean", "names"]] = Field(None, description="Kind of the question")
    value: Union[float, str, bool, List[str], Literal["N/A"]] = Field(..., description="Answer to the question")
    references: List[SourceReference] = Field([], description="References to the source material")

class AnswerSubmission(BaseModel):
    team_email: str = Field(..., description="Email that your team used to register")
    submission_name: str = Field(..., description="Unique name of the submission")
    answers: List[Answer] = Field(..., description="List of answers to the questions")

PDF_DIRECTORY = "./pdf_documents"
PERSIST_DIRECTORY = "./chroma_db"
SUBMISSION_FILE = "submission.json"
CONFIG = "./config.json"
with open(CONFIG, "r") as f:
    config = json.load(f)
GIGACHAT_CREDENTIALS = config['creds']
GIGACHAT_SCOPE = "GIGACHAT_API_PERS"
TEAM_EMAIL = "st087790@student.spbu.ru"
SUBMISSION_NAME = "mazhara_v1"

def calculate_pdf_sha1(pdf_path: str) -> str:
    sha1 = hashlib.sha1()
    with open(pdf_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha1.update(chunk)
    return sha1.hexdigest()

def load_questions(questions_file: str) -> List[Question]:
    with open(questions_file, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)
    
    questions = []
    for q_data in questions_data:
        if isinstance(q_data, dict) and 'text' in q_data and 'kind' in q_data:
            questions.append(Question(**q_data))
    
    return questions

def load_pdf(pdf_path: Path) -> List[Document]:
    loader = PyMuPDF4LLMLoader(
        file_path=str(pdf_path),
        mode="page",
        extract_images=False,
        pages_delimiter="\n\n---\n\n"
    )
    return loader.load()

def load_pdfs_parallel(pdf_dir: str, max_workers: int = None) -> tuple[List[Document], Dict[str, str]]:
    documents = []
    pdf_hashes = {} 
    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    if max_workers is None:
        max_workers = os.cpu_count() or 4

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {executor.submit(load_pdf, pdf_path): pdf_path 
                         for pdf_path in pdf_files}
        for future in concurrent.futures.as_completed(future_to_file):
            pdf_path = future_to_file[future]
            try:
                docs = future.result()
                pdf_sha1 = calculate_pdf_sha1(str(pdf_path))
                pdf_hashes[pdf_path.name] = pdf_sha1
                for i, doc in enumerate(docs):
                    doc.metadata.update({
                        "source": pdf_path.name,
                        "pdf_sha1": pdf_sha1,
                        "page_index": i,
                        "chunk_type": "page"
                    })
                documents.extend(docs)
            except Exception as e:
                print(f"error processing {pdf_path.name}: {e}")
    
    return documents, pdf_hashes

def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks: List[Document]) -> Chroma:
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-small",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True},
            show_progress=True
        )
    except Exception as e:
        print(f"error loading embeddings: {e}")

    if os.path.exists(PERSIST_DIRECTORY):
        vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )
    else:
        batch_size = 200
        vector_store = None
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            
            if vector_store is None:
                vector_store = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=PERSIST_DIRECTORY
                )
            else:
                vector_store.add_documents(batch)
            vector_store.persist()
            time.sleep(1)
        vector_store.persist()
    return vector_store

def setup_llm():
    llm = GigaChat(
        credentials=GIGACHAT_CREDENTIALS,
        scope=GIGACHAT_SCOPE,
        model="GigaChat",
        temperature=0.05,
        max_tokens=500,
        verify_ssl_certs=False,
        timeout=60,
    )
    return llm

def create_prompt_for_question_type(question: Question) -> str:
    base_instructions = """
    Ты - ассистент, отвечающий на вопросы ТОЛЬКО на основе предоставленных документов.
    
    Контекст из документов:
    {context}
    
    Вопрос: {question}
    
    """
    
    if question.kind == "number":
        return base_instructions + """
        1. Найди в контексте точное число (год, количество, сумма и т.д.)
        2. Ответ должен быть ТОЛЬКО числом (целым или с плавающей точкой)
        3. Если число не найдено, ответь "N/A"
        4. Не добавляй пояснений, только число
        
        Ответ (только число или N/A):
        """
    
    elif question.kind == "boolean":
        return base_instructions + """
        1. Найди в контексте однозначный ответ (да/нет, true/false)
        2. Ответ должен быть ТОЛЬКО "true" или "false"
        3. Если ответ не найден, ответь "N/A"
        4. Не добавляй пояснений
        
        Ответ (только true/false или N/A):
        """
    
    elif question.kind == "names":
        return base_instructions + """
        1. Найди в контексте все имена, названия, перечисления
        2. Ответ должен быть массивом строк в формате JSON
        3. Пример: ["Иван Петров", "Мария Сидорова"]
        4. Если список пуст, верни пустой массив []
        5. Не добавляй пояснений, только JSON массив
        
        Ответ (только JSON массив):
        """
    
    else:
        return base_instructions + """
        1. Найди в контексте точное имя, название, термин
        2. Ответ должен быть ТОЛЬКО строкой с именем
        3. Если имя не найдено, ответь "N/A"
        4. Не добавляй пояснений
        
        Ответ (только строка или N/A):
        """

def parse_answer_by_kind(answer_text: str, kind: str) -> Union[float, str, bool, List[str], Literal["N/A"]]:

    answer_text = answer_text.strip()

    if answer_text.upper() in ["N/A", "ОТВЕТ НЕ НАЙДЕН", "NOT FOUND", ""]:
        return "N/A"
    
    try:
        if kind == "number":
            numbers = re.findall(r"-?\d+\.?\d*", answer_text)
            if numbers:
                num_str = numbers[0]
                if '.' in num_str:
                    return float(num_str)
                else:
                    return int(num_str)
            return "N/A"
        
        elif kind == "boolean":
            true_variants = ["true", "да", "yes", "верно", "истина"]
            false_variants = ["false", "нет", "no", "неверно", "ложь"]
            
            answer_lower = answer_text.lower()
            if any(variant in answer_lower for variant in true_variants):
                return True
            elif any(variant in answer_lower for variant in false_variants):
                return False
            return "N/A"
        
        elif kind == "names":
            try:
                json_match = re.search(r'\[.*\]', answer_text, re.DOTALL)
                if json_match:
                    names = json.loads(json_match.group())
                    if isinstance(names, list):
                        return names
            except:
                pass
        
        else:
            return answer_text.strip().strip('"\'')
    
    except Exception as e:
        print(f"error getting answer of type {kind}: {e}")
        return "N/A"

def create_rag_chain_for_question(vector_store, llm, question: Question):

    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 5,
            "score_threshold": 0.25
        }
    )
    
    prompt_template = create_prompt_for_question_type(question)
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
        verbose=False
    )
    
    return qa_chain

def process_questions(vector_store, llm, questions: List[Question], pdf_hashes: Dict[str, str]) -> List[Answer]:

    answers = []
    
    for _, question in enumerate(questions, 1):
        qa_chain = create_rag_chain_for_question(vector_store, llm, question)
        
        result = qa_chain.invoke({"query": question.text})
        
        parsed_value = parse_answer_by_kind(result['result'], question.kind)
        
        references = []
        seen_sources = set()
        
        for doc in result.get('source_documents', [])[:2]:
            source_key = f"{doc.metadata.get('pdf_sha1', '')}_{doc.metadata.get('page_index', 0)}"
            
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                
                pdf_sha1 = doc.metadata.get('pdf_sha1')
                if not pdf_sha1:
                    source_file = doc.metadata.get('source', '')
                    pdf_sha1 = pdf_hashes.get(source_file, 'unknown')
                
                references.append(SourceReference(
                    pdf_sha1=pdf_sha1,
                    page_index=doc.metadata.get('page_index', 0)
                ))
        
        answer = Answer(
            question_text=question.text,
            kind=question.kind,
            value=parsed_value,
            references=references
        )
        
        answers.append(answer)
    
    return answers

def main():
    try:
        questions = load_questions("questions.json")
    except FileNotFoundError:
        print("questions file not found")
        return
    documents, pdf_hashes = load_pdfs_parallel(PDF_DIRECTORY)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    llm = setup_llm()
    answers = process_questions(vector_store, llm, questions, pdf_hashes)
    submission = AnswerSubmission(
        team_email=TEAM_EMAIL,
        submission_name=SUBMISSION_NAME,
        answers=answers
    )
    
    with open(SUBMISSION_FILE, 'w', encoding='utf-8') as f:
        f.write(submission.model_dump_json(indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()