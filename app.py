
import streamlit as st
import recommender as rec


st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


if "page" not in st.session_state:
    st.session_state.page = "home"

if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

if "show_details" not in st.session_state:
    st.session_state.show_details = False


def show_home():
    st.title("🎬 Movie Recommendation System")
    st.write(
        "Welcome! Find movies similar to your favorite movies."
    )
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "🔎 Search Movies",
            use_container_width=True
        ):
            st.session_state.page = "search"
            st.rerun()
    with col2:
        if st.button(
            "📁 Check Project Files",
            use_container_width=True
        ):
            try:
                with st.spinner("Checking project files..."):

                    rec.check_project_files()
                    rec.load_data()
                st.success("Project files are ready!")
            except Exception as e:
                st.error(f"An error occurred: {e}")

def show_search():

    st.title("🔎 Movie Search")
    if st.button("← Back to Main Menu"):
        st.session_state.page = "home"
        st.session_state.selected_movie = None
        st.session_state.show_details = False
        st.rerun()
    st.divider()
    try:
        search_query = st.text_input(
            "Search for a movie",
            placeholder="Type a movie name... (e.g. gla)"
        )
        suggestions = []
        if search_query.strip():
            suggestions = rec.get_search_suggestions(
                search_query,
                limit=10
            )
        if suggestions:
            selected_movie = st.selectbox(
                "Suggested movies",
                suggestions
            )
            if st.button(
                "Find Similar Movies",
                use_container_width=True
            ):
                try:
                    st.session_state.selected_movie = selected_movie
                    st.session_state.show_details = False
                    st.rerun()
                except Exception as e:

                    st.error(str(e))

        elif search_query.strip():
            st.info("No matching movies found.")

    except rec.ProjectFilesMissingError as e:
        st.error(str(e))

        if st.button("Go to Check Project Files"):
            st.session_state.page = "home"
            st.rerun()
    if st.session_state.selected_movie:

        movie_name = st.session_state.selected_movie
        st.divider()
        st.subheader(
            f"Movies similar to: {movie_name}"
        )
        try:
            results = rec.recommend(
                movie_name,
                top_n=5
            )
            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )
            if st.button(
                "Why these movies?",
                use_container_width=True
            ):
                st.session_state.show_details = True
            if st.session_state.show_details:
                st.subheader("Recommendation Explanation")
                detailed_results = rec.recommend_detailed(
                    movie_name,
                    top_n=5
                )
                st.dataframe(
                    detailed_results,
                    use_container_width=True,
                    hide_index=True
                )
        except rec.ProjectFilesMissingError as e:
            st.error(str(e))
            if st.button("Go to Check Project Files"):
                st.session_state.page = "home"
                st.rerun()
        except rec.MovieNotFoundError as e:
            st.warning(str(e))

if st.session_state.page == "home":
    show_home()

elif st.session_state.page == "search":
    show_search()
