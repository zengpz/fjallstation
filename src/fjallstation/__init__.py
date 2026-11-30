"""fjallstation distributes data and RL environments for large-scale LLM training in the built environment.
Each RL episode runs in an ephemeral Docker container.

    import fjallstation

    corpus   = fjallstation.Corpus()     # domain text
    instruct = fjallstation.Instruct()   # chats
    env      = fjallstation.Env()        # modelling tasks with a verifiable reward (RLVR)

The data comes from a folder that you give (`FJALLSTATION_FARDKOST`). `Env()` needs the task image and the server
of this package: `fjallstation image` and `fjallstation server --fardkost <folder>`.
"""

from fjallstation.data import Corpus, Instruct
from fjallstation.env import Env

__all__ = ["Corpus", "Instruct", "Env"]
__version__ = "0.1.6"
