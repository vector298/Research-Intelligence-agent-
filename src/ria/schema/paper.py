from pydantic import BaseModel, Field, field_validator

class Paper(BaseModel):
    arxiv_id: str                      # our primary key, e.g. "2005.11401"
    openalex_ids: list[str] = []       # a list, because merged duplicates keep both
    doi: str | None = None
    title: str = Field(min_length=5)
    abstract: str = Field(min_length=100)
    authors: list[str] = Field(min_length=1)
    year: int = Field(ge=1991, le=2027)
    venue: str | None = None
    topics: list[str] = []
    references: list[str] = []         # OpenAlex IDs, used for CITES in Module 4
    cited_by_count: int = 0

    @field_validator("title", "abstract")
    @classmethod
    def squash_spaces(cls, v: str) -> str:
        return " ".join(v.split())