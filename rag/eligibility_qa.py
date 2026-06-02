import re

from rag.table_extractor import eligibility_store


def find_companies_in_question(
    question: str,
) -> list[str]:

    matches = []

    for company in eligibility_store.df["company"]:

        if company.lower() in question:
            matches.append(company)

    return matches


def answer_eligibility_question(
    question: str,
):

    q = question.lower()

    # ==================================================
    # Highest package
    # ==================================================

    ranking_words = {
        "highest",
        "best",
        "top",
        "maximum",
        "most",
    }

    pay_words = {
        "package",
        "salary",
        "pay",
        "paying",
    }

    if (
        any(word in q for word in ranking_words)
        and
        any(word in q for word in pay_words)
    ):

        top = (
            eligibility_store
            .sort_by(
                "package"
            )
            .iloc[0]
        )

        return (
            f"{top['company']} offers the highest package "
            f"of {top['package']} LPA."
        )

    # ==================================================
    # Bond-free companies
    # ==================================================

    if re.search(
        r"(bond.?free|no bond|without bond)",
        q
    ):

        df = eligibility_store.bond_free()

        if df.empty:
            return "No bond-free companies found."

        return (
            "Bond-free companies:\n\n"
            +
            "\n".join(
                f"- {company}"
                for company in df["company"]
            )
        )

    # ==================================================
    # Company matching
    # ==================================================

    company_matches = (
        find_companies_in_question(q)
    )

    # ==================================================
    # Comparison
    # ==================================================

    if len(company_matches) >= 2:

        df = eligibility_store.compare(
            company_matches
        )

        response = [
            "### Company Comparison\n"
        ]

        for _, row in df.iterrows():

            response.append(
                f"**{row['company']}**\n"
                f"- CGPA: {row['min_cgpa']}\n"
                f"- Backlogs: {row['max_backlogs']}\n"
                f"- Package: {row['package']} LPA\n"
                f"- Bond: {row['bond_years']} years\n"
                f"- Tech Focus: {row['tech_focus']}\n"
            )

        return "\n".join(
            response
        )

    # ==================================================
    # Single company lookup
    # ==================================================

    if len(company_matches) == 1:

        row = (
            eligibility_store
            .company(
                company_matches[0]
            )
        )

        if row:

            return (
                f"Company: {row['company']}\n\n"
                f"Minimum CGPA: {row['min_cgpa']}\n"
                f"Maximum Backlogs: {row['max_backlogs']}\n"
                f"Package: {row['package']} LPA\n"
                f"Bond: {row['bond_years']} years\n"
                f"Tech Focus: {row['tech_focus']}"
            )

    # ==================================================
    # Eligibility
    # ==================================================

    cgpa_match = re.search(
        r"(\d+(?:\.\d+)?)\s*cgpa",
        q
    )

    backlog_match = re.search(
        r"(\d+)\s*backlog",
        q
    )

    if cgpa_match:

        cgpa = float(
            cgpa_match.group(1)
        )

        backlogs = (
            int(
                backlog_match.group(1)
            )
            if backlog_match
            else 0
        )

        eligible = (
            eligibility_store
            .eligible(
                cgpa,
                backlogs
            )
            .sort_values(
                "package",
                ascending=False
            )
        )

        if eligible.empty:

            return (
                f"No companies match "
                f"CGPA {cgpa} and "
                f"{backlogs} backlog(s)."
            )

        return (
            f"Eligible companies for "
            f"CGPA {cgpa} and "
            f"{backlogs} backlog(s):\n\n"
            +
            "\n".join(
                f"- {company}"
                for company in eligible["company"]
            )
        )

    # ==================================================
    # Package threshold
    # ==================================================

    package_match = re.search(
        r"(\d+(?:\.\d+)?)\s*lpa",
        q
    )

    if (
        package_match
        and any(
            phrase in q
            for phrase in [
                "above",
                "greater",
                "more than",
                "at least",
            ]
        )
    ):

        package = float(
            package_match.group(1)
        )

        df = (
            eligibility_store
            .package_above(
                package
            )
            .sort_values(
                "package",
                ascending=False
            )
        )

        if df.empty:

            return (
                f"No companies offer "
                f"{package}+ LPA."
            )

        return (
            f"Companies offering at least "
            f"{package} LPA:\n\n"
            +
            "\n".join(
                f"- {company}"
                for company in df["company"]
            )
        )

    # ==================================================
    # Tech Focus
    # ==================================================

    all_keywords = set()

    for _, row in eligibility_store.df.iterrows():

        all_keywords.update(
            row["tech_focus"]
            .lower()
            .split()
        )

        all_keywords.update(
            topic.strip()
            for topic in row[
                "key_topics"
            ]
            .lower()
            .split(",")
        )

    for keyword in all_keywords:

        if keyword and keyword in q:

            df = (
                eligibility_store
                .tech_focus(
                    keyword
                )
            )

            if not df.empty:

                return (
                    f"Companies related to "
                    f"{keyword}:\n\n"
                    +
                    "\n".join(
                        f"- {company}"
                        for company in df[
                            "company"
                        ]
                    )
                )

    return None