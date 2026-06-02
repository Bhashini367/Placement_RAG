"""
table_extractor.py

Section 1 — Company Eligibility Profiles

Architecture:
PDF
 ↓
Camelot
 ↓
eligibility.json
 ↓
Pandas DataFrame
 ↓
EligibilityStore

No embeddings.
No chunking.
No vector search.

Section 1 is answered directly through Pandas queries.
"""

import os

import camelot
import pandas as pd


ELIGIBILITY_PAGE = "2"

COL_MAP = {
    0: "company",
    1: "min_cgpa",
    2: "max_backlogs",
    3: "package",
    4: "bond_years",
    5: "key_topics",
    6: "tech_focus",
}


class EligibilityStore:

    def __init__(
        self,
        pdf_path: str | None = None,
        json_path: str | None = None,
    ):

        base_dir = os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

        self.pdf_path = (
            pdf_path
            or os.path.join(
                base_dir,
                "data",
                "Placement_RAG_Dataset_Enhanced.pdf",
            )
        )

        self.json_path = (
            json_path
            or os.path.join(
                base_dir,
                "data",
                "eligibility.json",
            )
        )

        self.df = self._load_data()

    # ==================================================
    # Extraction
    # ==================================================

    def _extract_from_pdf(self) -> pd.DataFrame:

        tables = camelot.read_pdf(
            self.pdf_path,
            pages=ELIGIBILITY_PAGE,
            flavor="lattice",
        )

        if len(tables) == 0:
            raise ValueError(
                f"No table found on page {ELIGIBILITY_PAGE}"
            )

        df = tables[0].df

        df = df.rename(
            columns=COL_MAP
        )

        # Remove header row
        df = df[
            df["company"]
            .fillna("")
            .str.lower()
            .ne("company")
        ].reset_index(
            drop=True
        )

        # Numeric conversions
        df["min_cgpa"] = pd.to_numeric(
            df["min_cgpa"],
            errors="coerce",
        )

        df["max_backlogs"] = (
            pd.to_numeric(
                df["max_backlogs"],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

        df["package"] = pd.to_numeric(
            df["package"],
            errors="coerce",
        )

        df["bond_years"] = (
            pd.to_numeric(
                df["bond_years"],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

        # Cleanup company names
        df["company"] = (
            df["company"]
            .str.replace(
                ";",
                "",
                regex=False,
            )
            .str.strip()
        )

        # Remove invalid rows
        df = df.dropna(
            subset=[
                "company",
                "min_cgpa",
                "package",
            ]
        )

        return df

    # ==================================================
    # Cache
    # ==================================================

    def _save_cache(
        self,
        df: pd.DataFrame,
    ):

        os.makedirs(
            os.path.dirname(
                self.json_path
            ),
            exist_ok=True,
        )

        df.to_json(
            self.json_path,
            orient="records",
            indent=2,
        )

    def _load_data(
        self,
    ) -> pd.DataFrame:

        if os.path.exists(
            self.json_path
        ):

            try:

                print(
                    f"Loading eligibility cache: "
                    f"{self.json_path}"
                )

                return pd.read_json(
                    self.json_path
                )

            except Exception:

                print(
                    "Cache corrupted. Re-extracting..."
                )

        print(
            "Extracting eligibility table..."
        )

        df = self._extract_from_pdf()

        self._save_cache(df)

        print(
            f"Extracted {len(df)} companies."
        )

        return df

    # ==================================================
    # Query API
    # ==================================================

    def all_companies(
        self,
    ) -> pd.DataFrame:

        return self.df.copy()

    def company(
        self,
        name: str,
    ) -> dict | None:

        result = self.df[
            self.df["company"]
            .str.lower()
            .eq(
                name.lower()
            )
        ]

        if result.empty:
            return None

        return (
            result.iloc[0]
            .to_dict()
        )

    def compare(
        self,
        company_names: list[str],
    ) -> pd.DataFrame:

        names = {
            c.lower()
            for c in company_names
        }

        return (
            self.df[
                self.df["company"]
                .str.lower()
                .isin(names)
            ]
            .sort_values(
                "package",
                ascending=False,
            )
        )

    def eligible(
        self,
        cgpa: float,
        backlogs: int,
    ) -> pd.DataFrame:

        return self.df[
            (
                self.df["min_cgpa"]
                <= cgpa
            )
            &
            (
                self.df["max_backlogs"]
                >= backlogs
            )
        ]

    def bond_free(
        self,
    ) -> pd.DataFrame:

        return self.df[
            self.df["bond_years"]
            == 0
        ]

    def package_above(
        self,
        minimum_package: float,
    ) -> pd.DataFrame:

        return self.df[
            self.df["package"]
            >= minimum_package
        ]

    def tech_focus(
        self,
        keyword: str,
    ) -> pd.DataFrame:

        keyword = keyword.lower()

        return self.df[
            self.df["tech_focus"]
            .str.lower()
            .str.contains(
                keyword,
                na=False,
            )
            |
            self.df["key_topics"]
            .str.lower()
            .str.contains(
                keyword,
                na=False,
            )
        ]

    def sort_by(
        self,
        column: str,
        ascending: bool = False,
    ) -> pd.DataFrame:

        return self.df.sort_values(
            column,
            ascending=ascending,
        )

    def best_package_for_student(
        self,
        cgpa: float,
        backlogs: int,
    ) -> dict | None:

        eligible = self.eligible(
            cgpa,
            backlogs,
        )

        if eligible.empty:
            return None

        return (
            eligible
            .sort_values(
                "package",
                ascending=False,
            )
            .iloc[0]
            .to_dict()
        )


# Singleton instance used throughout project
eligibility_store = EligibilityStore()


if __name__ == "__main__":

    print(
        eligibility_store.company(
            "Amazon"
        )
    )

    print(
        eligibility_store.best_package_for_student(
            7.6,
            1,
        )
    )

    print(
        eligibility_store.compare(
            ["Amazon", "Google"]
        )
    )