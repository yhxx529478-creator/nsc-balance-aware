"""Compare frozen executable syntax while allowing clearer documentation."""
import ast

def executable_ast(source):
    """Return an AST fingerprint excluding module, class and function docstrings.

source is Python text. Comments are already excluded by the parser;
only leading documentation strings are removed here. Operators,
constants, imports, branches and executable statements remain compared.
The project scorers do not use __doc__ as an input to their computation.
    """
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            if (node.body and isinstance(node.body[0],ast.Expr)
                and isinstance(node.body[0].value,ast.Constant)
                and isinstance(node.body[0].value.value,str)):
                node.body=node.body[1:]
    return ast.dump(tree,include_attributes=False)
