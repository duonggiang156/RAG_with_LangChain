from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder




load_dotenv()
api_key = os.getenv("API_KEY")


if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = api_key

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

response = model.invoke("Hello from LangSmith tracing!")
print(response.content)

# print('=========================================================================================================================================================')

# messages = [
#     SystemMessage(content="Translate the following from English into Italian"),
#     HumanMessage(content="hi!"),
#     #AIMessage(content="I'm a superman")
# ]

# print('=========================================================================================================================================================')

# system_template = "Translate the following from English into {language}"
# prompt_template = ChatPromptTemplate.from_messages(
#     [("system", system_template), ("user", "{text}")]
# )
# prompt = prompt_template.invoke({"language": "Italian", "text": "hi!"})
# print(prompt)
# print(prompt.to_messages())
# response = model.invoke(prompt)
# print(response.content)

# print('=========================================================================================================================================================')

# prompt_template = PromptTemplate.from_template("Tell me a joke about {topic}")

# #prompt_template.invoke({"topic": "cats"})

# response = model.invoke(prompt_template.invoke({"topic": "cats"}))

# print(response.content)


# prompt_template = ChatPromptTemplate([
#     ("system", "You are a helpful assistant"),
#     MessagesPlaceholder("msgs")
# ])

# # Simple example with one message
# prompt_template.invoke({"msgs": [HumanMessage(content="hi!")]})

# More complex example with conversation history
# messages_to_pass = [
#     HumanMessage(content="What's the capital of France?"),
#     AIMessage(content="The capital of France is Paris."),
#     HumanMessage(content="And what about Germany?")
# ]

# formatted_prompt = prompt_template.invoke({"msgs": messages_to_pass})
# #print(formatted_prompt)
# ai_response = model.invoke(formatted_prompt)
# print(ai_response.content)

#print('=========================================================================================================================================================')



### HOI DAP LIEN TUC ###
# print("Hello cac ban lai la Chao day!")

# while True:
#     user_input = input("Bạn: ")
#     if user_input.lower() in ['quit', 'exit','q']:
#         print("Chào bạn nhé, mình bệu đây!")
#         break
    
#     try:
#         response = model.invoke(user_input)
#         print("Bot: ", response.content)
#     except Exception as e:
#         print("Error: ",e)


