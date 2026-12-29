"""add Smiles column to Products

Revision ID: 35e8c436a00d
Revises: 5d8ec74ac5b4
Create Date: 2026-08-11 00:00:00.000000

Adds the nullable Smiles column used by the MR-GNN drug-drug interaction
model (App/ML/ai_models/DDI). Existing rows will have Smiles = NULL until
backfilled; ContradictionService treats missing SMILES as "cannot be scored"
for that product rather than failing the whole request.
"""
from alembic import op
import sqlalchemy as sa


revision = '35e8c436a00d'
down_revision = '5d8ec74ac5b4'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)

    columns = [c["name"] for c in inspector.get_columns("Products")]
    if "Smiles" not in columns:
        op.add_column("Products", sa.Column("Smiles", sa.String(length=1000), nullable=True))
        print("Added Products.Smiles column")
    else:
        print("Products.Smiles column already exists")


def downgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)

    columns = [c["name"] for c in inspector.get_columns("Products")]
    if "Smiles" in columns:
        op.drop_column("Products", "Smiles")
        print("Dropped Products.Smiles column")
