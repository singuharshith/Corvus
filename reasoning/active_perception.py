"""Active perception recommendations."""


class ActivePerception:
    """Recommend a drone action to improve uncertain observation."""

    def recommend(self, confidence: float, actor_type: str) -> str:
        if confidence < 0.6:
            return "Move closer and obtain a longer view before escalating"
        if actor_type == "person":
            return "Hold position and monitor the person's next action"
        return "Continue patrol and keep the entity in frame"
