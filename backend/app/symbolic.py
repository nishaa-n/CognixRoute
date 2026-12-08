"""Bounded polynomial calculus and small rational matrix operations.
Only a whitelisted AST is constructed; no eval, sympify or parse_expr.
"""
import ast,re
from fractions import Fraction
import sympy as sp
X=sp.Symbol('x')
class Unsupported(ValueError):pass
def expression(text):
 if len(text)>250:raise Unsupported('Polynomial expression exceeds 250 characters')
 text=text.replace('^','**').replace('²','**2').replace('³','**3')
 text=re.sub(r'(\d)\s*x',r'\1*x',text)
 try:tree=ast.parse(text,mode='eval')
 except SyntaxError:raise Unsupported('Use a polynomial in x, for example 3*x^2+2*x+1')
 if len(list(ast.walk(tree)))>80:raise Unsupported('Expression exceeds 80 syntax nodes')
 def visit(n):
  if isinstance(n,ast.Expression):return visit(n.body)
  if isinstance(n,ast.Constant) and type(n.value) in (int,float) and abs(n.value)<=1000000:return sp.Rational(str(n.value))
  if isinstance(n,ast.Name) and n.id=='x':return X
  if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):return -visit(n.operand) if isinstance(n.op,ast.USub) else visit(n.operand)
  if isinstance(n,ast.BinOp):
   a=visit(n.left);b=visit(n.right)
   if isinstance(n.op,ast.Add):return a+b
   if isinstance(n.op,ast.Sub):return a-b
   if isinstance(n.op,ast.Mult):return a*b
   if isinstance(n.op,ast.Div) and not b.free_symbols and b!=0:return a/b
   if isinstance(n.op,ast.Pow) and b.is_Integer and 0<=b<=8:return a**b
  raise Unsupported('Only polynomial arithmetic in x is supported')
 value=visit(tree)
 try:p=sp.Poly(value,X)
 except sp.PolynomialError:raise Unsupported('Only polynomials in x are supported')
 if p.degree()>8:raise Unsupported('Polynomial maximum degree is 8')
 return p

def parse(prompt):
 low=prompt.strip().rstrip('.?!')
 m=re.fullmatch(r'(?:calculate |compute |find )?(?:the )?(derivative|differentiate|integral|integrate)(?: of)?\s+(.+?)(?:\s+(?:with respect to x|wrt x|dx))?',low,re.I)
 if m:
  p=expression(m.group(2));return {'kind':'derivative' if m.group(1).lower() in ('derivative','differentiate') else 'integral','coefficients':{int(k[0]):str(v) for k,v in p.terms()},'expression':str(p.as_expr())}
 m=re.fullmatch(r'(?:calculate |compute |find )?(?:the )?(determinant|inverse|transpose)(?: of)?(?: (?:the )?matrix)?\s*(\[.*\])',low,re.I)
 if m:
  if len(m.group(2))>700:raise Unsupported('Matrix input exceeds limit')
  try:a=ast.literal_eval(m.group(2))
  except (ValueError,SyntaxError):raise Unsupported('Use a nested numeric list for the matrix')
  if not isinstance(a,list) or not 1<=len(a)<=4 or any(not isinstance(row,list) or len(row)!=len(a) for row in a):raise Unsupported('Use a square matrix of at most 4 rows')
  if any(type(v) not in (int,float) or abs(v)>1000000 for row in a for v in row):raise Unsupported('Matrix entries must be bounded real numbers')
  return {'kind':m.group(1).lower(),'matrix':a}
 raise Unsupported('Supported symbolic syntax: differentiate x^3; integrate 2*x; determinant [[1,2],[3,4]]')
def compute(prompt):
 p=parse(prompt);kind=p['kind']
 if 'matrix' in p:
  a=sp.Matrix([[sp.Rational(str(v)) for v in r] for r in p['matrix']])
  try:result=a.det() if kind=='determinant' else a.inv() if kind=='inverse' else a.T
  except Exception:raise Unsupported('Matrix is singular; its inverse does not exist')
  value=str(result) if kind=='determinant' else [[str(v) for v in row] for row in result.tolist()]
  tex=sp.latex(result)
 else:
  expr=sum(sp.Rational(v)*X**int(k) for k,v in p['coefficients'].items())
  result=sp.diff(expr,X) if kind=='derivative' else sp.integrate(expr,X)
  value=str(result);tex=sp.latex(result)+(' + C' if kind=='integral' else '')
 return {'operation':'symbolic','value':value,'formatted':str(value),'params':p,'markdown':'**'+kind.capitalize()+'**\n\n\\['+tex+'\\]','steps':['Parsed a bounded polynomial / rational matrix using a whitelisted syntax tree.'],'formula':kind}
def determinant(a):
 if len(a)==1:return a[0][0]
 return sum(((-1)**j)*a[0][j]*determinant([r[:j]+r[j+1:] for r in a[1:]]) for j in range(len(a)))
def verify(r):
 p=r['params'];kind=p['kind'];good=False
 if 'matrix' in p:
  a=[[Fraction(str(v)) for v in row] for row in p['matrix']];n=len(a)
  if kind=='determinant':good=Fraction(r['value'])==determinant(a)
  else:
   b=[[Fraction(v) for v in row] for row in r['value']]
   good=all(b[j][i]==a[i][j] for i in range(n) for j in range(n)) if kind=='transpose' else all(sum(a[i][k]*b[k][j] for k in range(n))==int(i==j) for i in range(n) for j in range(n))
 else:
  coefficients={int(k):Fraction(v) for k,v in p['coefficients'].items()};expected={k-1:v*k for k,v in coefficients.items() if k} if kind=='derivative' else {k+1:v/Fraction(k+1) for k,v in coefficients.items()}
  result=expression(r['value']);actual={int(k[0]):Fraction(str(v)) for k,v in result.terms() if v}
  good=actual=={k:v for k,v in expected.items() if v}
 return {'passed':bool(good),'method':'Independent Fraction coefficient calculus / Laplace determinant expansion / rational matrix identity check'}
