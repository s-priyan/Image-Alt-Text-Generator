# packages import

# LangChain packages 
from langchain_openai import AzureChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

# LangGraph packages 
from langgraph.graph import StateGraph, START, END

# Python packages 
from dotenv import load_dotenv
from typing import TypedDict, Literal, List
import base64
from pydantic import BaseModel, Field

load_dotenv(override=True)

class ComplexityClassifier(BaseModel):
    complexity: Literal["Simple", "Moderate", "Complex"] = Field(
        ...,
        description="Classify if the image requires a simple or moderate or complex based on the effort required to write an alt text aid the visually impaired according to EAA guidelines"
    )
    context_info: str = Field(
        ...,
        description="Provide the context information for the classification, such as the reasoning behind the complexity level."
    )

class SingleImageDescription(BaseModel):
    alt_text_label: str = Field(description="An alt text label for the image")

class ImageInformation(BaseModel):
    alt_text_labels: List[SingleImageDescription]

class FeedBackImageComplexity(BaseModel):
    feedback_img_complexity : str 
    feedback_img_complexity_status : bool = Field(description="if you are not statisfied with the result and retry needed retun True or False")

class FeedBackAltText(BaseModel):
    feedback_alt_text : str 
    feedback_alt_text_status : bool = Field(description="if you are not statisfied with the result and retry needed retun True or False")

llm = AzureChatOpenAI(model="gpt", api_version="****")

parser_img = JsonOutputParser(pydantic_object=ComplexityClassifier)
parser_alt = JsonOutputParser(pydantic_object=ImageInformation)
parser_img_complexity = JsonOutputParser(pydantic_object=FeedBackImageComplexity) 
parser_alt_text = JsonOutputParser(pydantic_object=FeedBackAltText) 

# define the state class 
class State(TypedDict):
    image_path : str = Field (
        ...,
        description="image path to be loaded"
    )
    image : str = Field(
        ...,
        description="base64 string of loaded image"
    )
    cross_referenced_description : str = Field(
        ...,
        descrption = "cross reference context which refer the image"
    )
    prompt : str = Field(
        ...,
        description="Derived prompt for alter text label generation"
    )
    image_complexity : Literal["Simple", "Moderate", "Complex"] = Field(
        ...,
        description="Classify if the image requires a simple or moderate or complex based on the effort required to write an alt text aid the visually impaired according to EAA guidelines"
    )
    image_complexity_feedback : str = None
    image_complexity_feedback_status: bool = False
    context_info : str = Field(
        ...,
        description="Provide the context information for the classification, such as the reasoning behind the complexity level."
    )
    alter_text_labels : List[SingleImageDescription]
    alter_text_feedback : str = None
    alter_text_feedback_status : bool = False
    confidence_score : float = Field(
        ...,
        description="confidence score of the generated alter text label, score between 0-1"
    )

# intiate the graph builder
graph_builder = StateGraph(State)

# define the nodes 
def load_image(old_state: State) -> State:
    with open(old_state["image_path"], "rb") as image_file:
        return {"image" : base64.b64encode(image_file.read()).decode("utf-8")}   
    
def image_complexity_analyzer(old_state: State) -> State:
    chain = llm | parser_img
    if old_state["image_complexity_feedback"] != None:
        result = chain.invoke([
            {
                "role": "system",
                "content": f"""
                    You are an expert in analyzing images from STEM domain for accessibility purposes. Your task is to classify each image according to its visual complexity as one of the following three categories: Simple, Moderate, or Complex. Use the detailed criteria below.

                == Complexity Criteria ==
                
                Simple
                - Photos of people, objects, places, animals.
                - Logos, icons, and clear single items.
                - Minimal or no text within the image.
                Output: Simple
                
                Moderate
                - Scientific, technical, or medical images like X-rays, anatomy diagrams, microscope images.
                - Visuals showing physical phenomena (graphs without labels, charts without detailed legends).
                - Few or no text labels.
                Output: Moderate
                
                Complex
                - Flowcharts, process diagrams, organizational charts.
                - Maps (geographic or schematic).
                - Any scientific image that includes many text labels or annotations.
                - Infographics with data, technical schematics with symbols, detailed illustrations with extensive labels.
                - Any image where understanding requires reading labels, legends, or interpreting multiple relationships.
                Output: Complex
                
                == Decision Rules ==
                1. Photos of real-world objects or people are always Simple.
                2. Medical/scientific imagery is Moderate unless there are many labels, in which case it is Complex.
                3. Diagrams, charts, maps with text are always Complex.
                4. Alway provides the justification for the classification as context information.
                
                Feedback for previous attempt:
                {old_state["image_complexity_feedback"]}

                """
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text":"Classify the following image based on complexity level:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                    {"type": "text", "text": parser_img.get_format_instructions()},
                ]
            }
        ])
    else:
        result = chain.invoke([
            {
                "role": "system",
                "content": """
                    You are an expert in analyzing images from STEM domain for accessibility purposes. Your task is to classify each image according to its visual complexity as one of the following three categories: Simple, Moderate, or Complex. Use the detailed criteria below.

                == Complexity Criteria ==
                
                Simple
                - Photos of people, objects, places, animals.
                - Logos, icons, and clear single items.
                - Minimal or no text within the image.
                Output: Simple
                
                Moderate
                - Scientific, technical, or medical images like X-rays, anatomy diagrams, microscope images.
                - Visuals showing physical phenomena (graphs without labels, charts without detailed legends).
                - Few or no text labels.
                Output: Moderate
                
                Complex
                - Flowcharts, process diagrams, organizational charts.
                - Maps (geographic or schematic).
                - Any scientific image that includes many text labels or annotations.
                - Infographics with data, technical schematics with symbols, detailed illustrations with extensive labels.
                - Any image where understanding requires reading labels, legends, or interpreting multiple relationships.
                Output: Complex
                
                == Decision Rules ==
                1. Photos of real-world objects or people are always Simple.
                2. Medical/scientific imagery is Moderate unless there are many labels, in which case it is Complex.
                3. Diagrams, charts, maps with text are always Complex.
                4. Alway provides the justification for the classification as context information.
                
                Do not guess outside of these rules.
                == Output Format ==
                Return the output strictly in this JSON format:
                {
                    "complexity": "Simple"
                    "context_info": ""
                }
                """
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text":"Classify the following image based on complexity level:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                    {"type": "text", "text": parser_img.get_format_instructions()},
                ]
            }
        ])
        # print(result)

    return {"image_complexity": result["complexity"],
            "context_info": result["context_info"]}  

def image_complexity_optimizer(old_state: State) -> State:
    chain = llm | parser_img_complexity
    result = chain.invoke([
        {
            "role": "system",
            "content": """
            You are a judge. Your task is to validate each image according to its visual complexity as one of the following three categories: Simple, Moderate, or Complex. Use the detailed criteria below.

            == Complexity Criteria ==
            
            Simple
            - Photos of people, objects, places, animals.
            - Logos, icons, and clear single items.
            - Minimal or no text within the image.
    
            Moderate
            - Scientific, technical, or medical images like X-rays, anatomy diagrams, microscope images.
            - Visuals showing physical phenomena (graphs without labels, charts without detailed legends).
            - Few or no text labels.

            Complex
            - Flowcharts, process diagrams, organizational charts.
            - Maps (geographic or schematic).
            - Any scientific image that includes many text labels or annotations.
            - Infographics with data, technical schematics with symbols, detailed illustrations with extensive labels.
            - Any image where understanding requires reading labels, legends, or interpreting multiple relationships.
            
            == Decision Rules ==
            1. Photos of real-world objects or people are always Simple.
            2. Medical/scientific imagery is Moderate unless there are many labels, in which case it is Complex.
            3. Diagrams, charts, maps with text are always Complex.
            4. Alway provides the justification for the classification as context information.
            
            Carefully check the given result is align with the given define criteria and comeup with the feedback
            """
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text":f"The following image classified as {old_state["image_complexity"]}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                {"type": "text", "text": parser_img_complexity.get_format_instructions()},
            ]
        }
    ])

    return{"image_complexity_feedback" : result["feedback_img_complexity"],
           "image_complexity_feedback_status" : result["feedback_img_complexity_status"]}


def prompt_selector(old_state: State) -> State:
    if old_state["image_complexity"] == "Simple":
        prompt = f"""You are given an image along with detailed context. Your task is to:

                            1. Understand the image based on the provided context, which includes:
                            - complexity: {old_state["image_complexity"]}
                            - context information: {old_state["context_info"]}
                            - cross-referenced description: {old_state["cross_referenced_description"]}

                            2. Based on this information, generate 5 distinct **alt text labels** for the image:
                            - The labels should be **fact-based**, **concise**, and suitable for screen readers.
                            - **Do not mention the complexity level** explicitly in the alt text.
                            - The alt text should capture the **key visual and technical features** of the image.
                            - Ensure the output alt text is **between 40 and 50 characters** in length.
                            """        
        
    elif old_state["image_complexity"] == "Moderate":    
        prompt = f"""You are given an image along with detailed context. Your task is to:

                            1. Understand the image based on the provided context, which includes:
                            - complexity: {old_state["image_complexity"]}
                            - context information: {old_state["context_info"]}
                            - cross-referenced description: {old_state["cross_referenced_description"]}

                            2. Based on this information, generate 5 distinct **alt text labels** for the image:
                            - The labels should be **fact-based**, **concise**, and suitable for screen readers.
                            - **Do not mention the complexity level** explicitly in the alt text.
                            - The alt text should capture the **key visual and technical features** of the image.
                            - Ensure the output alt text is **between 150 and 180 characters** in length.
                            """    

    elif old_state["image_complexity"] == "Complex":
        prompt = f"""You are given an image along with detailed context. Your task is to:

                            1. Understand the image based on the provided context, which includes:
                            - complexity: {old_state["image_complexity"]}
                            - context information: {old_state["context_info"]}
                            - cross-referenced description: {old_state["cross_referenced_description"]}

                            2. Based on this information, generate 5 distinct **alt text labels** for the image:
                            - The labels should be **fact-based**, **concise**, and suitable for screen readers.
                            - **Do not mention the complexity level** explicitly in the alt text.
                            - The alt text should capture the **key visual and technical features** of the image.
                            - Ensure the output alt text is **between 300 and 400 characters** in length.
                            """            
        
    return {"prompt": prompt}

def alter_text_generator(old_state: State) -> State:
   vision_chain = llm | parser_alt
   if old_state["alter_text_feedback"]:
       result = vision_chain.invoke([
            {
                "role": "system",
                "content": f"""{old_state["prompt"]}
                            Feedback for previous attempt: {old_state["alter_text_feedback"]}
                            """                
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Generate the alter text labels"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                    {"type": "text", "text": parser_alt.get_format_instructions()},
                ]
            }
        ])  
   else:
       result = vision_chain.invoke([
            {
                "role": "system",
                "content": f"{old_state["prompt"]}"
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Generate the alter text labels"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                    {"type": "text", "text": parser_alt.get_format_instructions()},
                ]
            }
        ])      

   return {"alter_text_labels" : result["alt_text_labels"]} 

def alter_text_optimizer(old_state: State) -> State:
    optimizer_chain = llm | parser_alt_text
    result = optimizer_chain.invoke([
        {
            "role": "system",
            "content": f"""You are given an image along with the alt text labels. Your task is to:

                            1. Understand the image based on the provided context, which includes:
                            - complexity: {old_state["image_complexity"]}
                            - context information: {old_state["context_info"]}
                            - cross-referenced description: {old_state["cross_referenced_description"]}
                            
                            2. Come up with the feedback of the assigned alt text labels with repect to the image"""
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"The following image is assigned with these alt text labels {old_state["alter_text_labels"]}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{old_state["image"]}"}},
                {"type": "text", "text": parser_alt_text.get_format_instructions()},
            ]
        }
    ])

    return {"alter_text_feedback" : result["feedback_alt_text"],
            "alter_text_feedback_status" : result["feedback_alt_text_status"]}

def image_complexity_retry_condition(old_state : State) -> State:
    if old_state["image_complexity_feedback_status"]:
        return "image_complexity_analyzer"
    else:
        return "prompt_selector"
    
def alter_text_retry_condition(old_state: State) -> State:
    if old_state["alter_text_feedback_status"]:
        return "alter_text_generator"
    else:
        return "END"


# Add node and edges to 
graph_builder.add_node("load_image", load_image)
graph_builder.add_node("image_complexity_analyzer", image_complexity_analyzer)
graph_builder.add_node("image_complexity_optimizer", image_complexity_optimizer)
graph_builder.add_node("prompt_selector", prompt_selector)
graph_builder.add_node("alter_text_generator", alter_text_generator)
graph_builder.add_node("alter_text_optimizer", alter_text_optimizer)

graph_builder.add_edge(START, "load_image")
graph_builder.add_edge("load_image", "image_complexity_analyzer")
graph_builder.add_edge("image_complexity_analyzer", "image_complexity_optimizer")
graph_builder.add_conditional_edges("image_complexity_optimizer", image_complexity_retry_condition, {"prompt_selector": "prompt_selector",
                                                                                                    "image_complexity_analyzer": "image_complexity_analyzer"})
graph_builder.add_edge("prompt_selector", "alter_text_generator")
graph_builder.add_edge("alter_text_generator", "alter_text_optimizer")
graph_builder.add_conditional_edges("alter_text_optimizer", alter_text_retry_condition, {"END":END,
                                                                                         "alter_text_generator": "alter_text_generator"})

#comple the graph 
graph = graph_builder.compile()

#invoke the graph
#define the initial state 
start_state = State(image_path = "../statics/simple_agent_with_tools.png", 
                    cross_referenced_description = None,
                    image_complexity_feedback = None,
                    image_complexity_feedback_status = False,
                    alter_text_feedback = None,
                    alter_text_feedback_status = False

                    )
result = graph.invoke(start_state)
print(result["alter_text_labels"])