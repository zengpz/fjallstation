"""fjallstation distributes data and RL environments for large-scale LLM training in the built environment.
Each RL episode runs in an ephemeral Docker container.

    import fjallstation

    corpus   = fjallstation.Corpus()     # domain text
    instruct = fjallstation.Instruct()   # chats
    env      = fjallstation.Env()        # modelling tasks with a verifiable reward (RLVR)

The data comes from a folder that you give to the server of this package: `fjallstation server --fardkost <folder>`.
The three calls get their data from the server (`FJALLSTATION_SERVER`, default http://127.0.0.1:8040). `Env()` also
needs the task image: `fjallstation image`.
"""

from fjallstation.data import Corpus, Instruct
from fjallstation.env import Env

__all__ = ["Corpus", "Instruct", "Env"]
__version__ = "0.2.1"
