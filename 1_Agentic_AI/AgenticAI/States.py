import os

########## 1) Typed Dict ##########

from typing import TypedDict

class State(TypedDict):
    topic : str
    summary : str
    score : int


######### 2) pydantic #############

from pydantic import BaseModel, field_validator

class State(BaseModel):
    topic : str
    summary : str = ""
    score : int

    @field_validator
    def score_positiv(cls, v):
        if v<0:
            raise ValueError("Should be +ve")


########### 3) Dataclass #############

from dataclasses import dataclass, field

@dataclass
class State:
    topic : str = ""
    summary : str = ""
    messages : list = field(default_factory=list)


################ 4) -- ################

from langgraph.graph import MessagesState

class State(MessagesState):
    user_name : str
    language : str