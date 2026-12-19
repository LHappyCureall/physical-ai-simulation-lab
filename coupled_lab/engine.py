"""V27 extension of the shared compliant contact kernel."""
from implicit_lab.engine import Engine as Base
from .solver import solve


class Engine(Base):
    def contact(self,args,mode,diagnostics):
        answer = solve(*args,mode='adaptive' if mode=='fixed' else mode,diagnostics=diagnostics)
        return answer if diagnostics else (answer,{})
