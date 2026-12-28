"""Problems a user can solve. ``code`` lets a program show its own text."""


class CaseError(ValueError):
    def __init__(self, code, message, **info):
        super().__init__(message)
        self.code, self.info = code, info


class Note(str):
    """Something that was fixed or guessed while loading; reads like a string."""

    def __new__(cls, code, message, **info):
        self = super().__new__(cls, message)
        self.code, self.info = code, info
        return self
