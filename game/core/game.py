from enum import Enum

class TetrisGame:
    class Shapes(Enum):
        I = 1
        O = 2
        L = 3
        J = 4
        S = 5
        Z = 6
        T = 7
        

    def __init__(self):
        self.board : list[list[int]] = [[0 for _ in range(10)] for _ in range(20)]
        self.ShapesForm = [None] * (len(self.Shapes) + 1)


        self.ShapesForm[self.Shapes.I.value] = [[1,1,1,1]]
        self.ShapesForm[self.Shapes.O.value] = [[2,2], [2,2]]
        self.ShapesForm[self.Shapes.L.value] = [[3,0,0], [3,0,0], [3,3,3]]
        self.ShapesForm[self.Shapes.J.value] = [[0,0,4], [0,0,4], [4,4,4]]
        self.ShapesForm[self.Shapes.S.value] = [[0,5,5], [5,5,0]]
        self.ShapesForm[self.Shapes.Z.value] = [[6,6,0], [0,6,6]]
        self.ShapesForm[self.Shapes.T.value] = [[7,7,7], [0,7,0]]
    
